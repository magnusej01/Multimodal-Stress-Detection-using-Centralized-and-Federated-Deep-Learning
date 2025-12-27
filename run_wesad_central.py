import os
import argparse
import time
import warnings
import json, csv
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # ✅ added for saving plots

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    f1_score, accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.ensemble import RandomForestClassifier

# Use shared implementations
from .models import FastCNN1D, CNNLSTM
from .data import map_to_3class, load_bimodal, class_weights as class_weights_vec, make_loader

# speed niceties (safe)
warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def set_seed(s: int):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def check_files(data_dir):
    print(f"Checking data_dir: {data_dir}")
    needed = [
        "wesad_cnn_wrist_X.npy",
        "wesad_cnn_chest_X.npy",
        "wesad_cnn_y.npy",
        "wesad_window_meta.csv",
        "wesad_ml_features.csv",
    ]
    for f in needed:
        print(f"  {f}: {'OK' if os.path.exists(os.path.join(data_dir, f)) else 'MISSING'}")


def make_model(name, in_ch, n_classes, width=128, dropout=0.10, lstm_dim=128):
    if name == "cnn":
        return FastCNN1D(in_ch, n_classes, width=width, dropout=dropout)
    elif name == "cnn_lstm":
        return CNNLSTM(in_ch, n_classes, width=width, dropout=dropout, lstm_dim=lstm_dim)
    raise ValueError("model must be 'cnn' or 'cnn_lstm'")


def make_loader_fast(X, y, idx, batch, device, shuffle):
    return make_loader(X, y, idx, batch_size=batch, device=device, shuffle=shuffle, workers=0)


#  RF runner (saves)
def run_rf_save(features_csv: str, run_dir: Path):
    print("\n==== Random Forest (LOSO, 3-class) ====")
    df = pd.read_csv(features_csv)
    if not {"subject", "label"}.issubset(df.columns):
        raise ValueError("wesad_ml_features.csv must contain 'subject' and 'label' columns")

    # labels, groups, features
    y = map_to_3class(df["label"].astype(int).values)
    groups = df["subject"].values
    feature_cols = df.drop(columns=["subject", "start", "end", "label"], errors="ignore").columns
    X = df[feature_cols].fillna(0.0).values

    logo = LeaveOneGroupOut()
    accs, f1s, times = [], [], []
    all_yt, all_yp = [], []
    fold_rows = []

    for i, (tr, te) in enumerate(logo.split(X, y, groups), start=1):
        t0 = time.time()
        classes = np.unique(y[tr])
        cw = compute_class_weight("balanced", classes=classes, y=y[tr])
        class_weight = {int(c): float(w) for c, w in zip(classes, cw)}
        clf = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            n_jobs=-1,
            random_state=42,  # seeded by outer set_seed
            class_weight=class_weight
        )
        clf.fit(X[tr], y[tr])
        yp = clf.predict(X[te])
        dt = time.time() - t0

        yt = y[te]
        acc = accuracy_score(yt, yp)
        f1m = f1_score(yt, yp, average="macro")
        accs.append(acc); f1s.append(f1m); times.append(dt)
        all_yt.append(yt); all_yp.append(yp)

        sid = groups[te][0]
        fold_rows.append({"fold": i, "sid": str(sid), "acc": float(acc), "f1": float(f1m), "time": float(dt)})
        print(f"Fold {i:02d} (SID={sid}) | acc={acc:.3f}  F1={f1m:.3f}  time={int(dt//60)}m{int(dt%60)}s")

    yt = np.concatenate(all_yt)
    yp = np.concatenate(all_yp)
    print("\nRF — LOSO summary:")
    print("  acc:      {:.3f} ± {:.3f}".format(np.mean(accs), np.std(accs)))
    print("  macro-F1: {:.3f} ± {:.3f}".format(np.mean(f1s), np.std(f1s)))
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    rep = classification_report(yt, yp, target_names=["Relaxed", "Stress", "Amusement"], digits=3)
    print("\nRF — Confusion matrix (rows=true, cols=pred, classes=[Relaxed,Stress,Amusement]):\n", cm)
    print("\nRF — Classification report:\n", rep)

    # save artifacts
    with open(run_dir / "RF_folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["fold", "sid", "acc", "f1", "time"])
        w.writeheader(); w.writerows(fold_rows)
    np.savetxt(run_dir / "RF_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    with open(run_dir / "RF_classification_report.txt", "w") as f:
        f.write(rep)
    with open(run_dir / "RF_summary.json", "w") as f:
        json.dump({
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
        }, f, indent=2)

    # === NEW: Feature Importance logging (train once on FULL matrix for interpretation) ===
    print("\nComputing Random Forest feature importances on full dataset (for interpretation)...")
    clf_all = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced"
    )
    clf_all.fit(X, y)
    importances = clf_all.feature_importances_

    # Save full ranked list
    fi_df = pd.DataFrame({"feature": feature_cols, "importance": importances}) \
                .sort_values("importance", ascending=False)
    fi_df.to_csv(run_dir / "RF_feature_importance.csv", index=False)
    print("Saved: RF_feature_importance.csv")

    # Plot top-K (publication-ready)
    top_k = min(20, len(fi_df))
    top = fi_df.head(top_k)
    plt.figure(figsize=(10, 6))
    plt.barh(top["feature"][::-1], top["importance"][::-1])
    plt.title(f"Random Forest Feature Importance (Top {top_k})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(run_dir / f"RF_feature_importance_top{top_k}.png", dpi=200)
    plt.close()
    print(f"Saved: RF_feature_importance_top{top_k}.png")

    # Optional: group by modality prefix (EDA_, BVP_, TEMP_, ACC_, ECG_, RESP_, EMG_)
    prefixes = ["EDA", "BVP", "TEMP", "ACC", "ECG", "RESP", "EMG"]
    modality_sum = {}
    for p in prefixes:
        mask = [str(f).startswith(p + "_") for f in feature_cols]
        if any(mask):
            modality_sum[p] = float(importances[np.array(mask)].sum())
    if modality_sum:
        mod_df = pd.DataFrame(
            sorted(modality_sum.items(), key=lambda kv: kv[1], reverse=True),
            columns=["modality", "total_importance"]
        )
        mod_df.to_csv(run_dir / "RF_modality_importance.csv", index=False)
        plt.figure(figsize=(7, 5))
        plt.bar(mod_df["modality"], mod_df["total_importance"])
        plt.title("RF Importance by Modality")
        plt.ylabel("Summed Importance")
        plt.tight_layout()
        plt.savefig(run_dir / "RF_modality_importance.png", dpi=200)
        plt.close()
        print("Saved: RF_modality_importance.csv / .png")

    # Print top-5 to console for quick check
    print("\nTop-5 RF features:")
    for _, row in top.head(5).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")


# DL LOSO runner (saves)
def train_eval_dl_save(model_name, X, y, groups, args, device, n_classes=3, run_dir: Path = None):
    in_ch = X.shape[1]
    amp_ok = bool(args.mixed_precision) and device.type == "cuda"

    logo = LeaveOneGroupOut()
    accs, f1s, times = [], [], []
    all_yt, all_yp, all_proba = [], [], []
    fold_rows = []

    for i, (tr, te) in enumerate(logo.split(X, y, groups), start=1):
        model = make_model(model_name, in_ch, n_classes, width=args.width, dropout=args.dropout, lstm_dim=args.lstm_dim).to(device)
        if bool(args.compile) and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                model = torch.compile(model)
            except Exception:
                pass

        # class weights and optimizer
        weights = class_weights_vec(y[tr], n_classes, device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler(enabled=amp_ok)

        tr_loader = make_loader_fast(X, y, tr, args.batch_size, device, shuffle=True)
        te_loader = make_loader_fast(X, y, te, args.batch_size, device, shuffle=False)

        t0 = time.time()
        # train
        for _ in range(args.epochs):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                optim.zero_grad(set_to_none=True)
                ctx = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_ok)
                with ctx:
                    logits = model(xb)
                    loss = criterion(logits, yb)
                if amp_ok:
                    scaler.scale(loss).backward()
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    optim.step()

        # eval
        model.eval()
        preds, targs, probas = [], [], []
        with torch.no_grad():
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_ok)
            with ctx:
                for xb, yb in te_loader:
                    xb = xb.to(device)
                    logits = model(xb)
                    preds.append(logits.argmax(1).cpu().numpy())
                    targs.append(yb.numpy())
                    probas.append(torch.softmax(logits, dim=1).cpu().numpy())

        yp = np.concatenate(preds)
        yt = np.concatenate(targs)
        proba = np.concatenate(probas)
        dt = time.time() - t0

        acc = accuracy_score(yt, yp)
        f1m = f1_score(yt, yp, average="macro")
        accs.append(acc); f1s.append(f1m); times.append(dt)
        all_yt.append(yt); all_yp.append(yp); all_proba.append(proba)
        sid = groups[te][0]
        fold_rows.append({"fold": i, "sid": str(sid), "acc": float(acc), "f1": float(f1m), "time": float(dt)})
        print(f"Fold {i:02d} (SID={sid}) | acc={acc:.3f}  F1={f1m:.3f}  time={int(dt//60)}m{int(dt%60)}s")

    yt = np.concatenate(all_yt)
    yp = np.concatenate(all_yp)
    proba_all = np.concatenate(all_proba)

    print(f"\n{model_name.upper()} — LOSO summary:")
    print("  acc:      {:.3f} ± {:.3f}".format(np.mean(accs), np.std(accs)))
    print("  macro-F1: {:.3f} ± {:.3f}".format(np.mean(f1s), np.std(f1s)))
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    rep = classification_report(yt, yp, target_names=["Relaxed", "Stress", "Amusement"], digits=3)
    print(f"\n{model_name.upper()} — Confusion matrix (rows=true, cols=pred, classes=[Relaxed,Stress,Amusement]):\n", cm)
    print(f"\n{model_name.upper()} — Classification report:\n", rep)

    # AUC metrics
    try:
        Yb = np.eye(n_classes, dtype=int)[yt]
        roc_macro = roc_auc_score(Yb, proba_all, average="macro", multi_class="ovr")
    except Exception:
        roc_macro = 0.0
    pr_per = {}
    for k in range(n_classes):
        try:
            pr_per[k] = average_precision_score(Yb[:, k], proba_all[:, k])
        except Exception:
            pr_per[k] = 0.0
    pr_macro = float(np.mean(list(pr_per.values()))) if pr_per else 0.0

    # save artifacts
    if run_dir is not None:
        prefix = model_name.upper()
        with open(run_dir / f"{prefix}_folds.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["fold", "sid", "acc", "f1", "time"])
            w.writeheader(); w.writerows(fold_rows)
        np.savetxt(run_dir / f"{prefix}_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        with open(run_dir / f"{prefix}_classification_report.txt", "w") as f:
            f.write(rep)
        with open(run_dir / f"{prefix}_summary.json", "w") as f:
            json.dump({
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s)),
                "roc_auc_macro": float(roc_macro),
                "pr_auc_macro": pr_macro,
                "pr_auc_per_class": {int(k): float(v) for k, v in pr_per.items()},
            }, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="WESAD (bimodal) central trainer — saves artifacts")
    ap.add_argument("--data_dir", type=str, default="C:\\Users\\magnu\\OneDrive - Kristiania\\Autum 2025\\AI Healthcare\\WESAD\\processed_wesad_bimodal",
                    help="Folder with processed files")

    # Which models to run
    ap.add_argument("--run_rf", type=int, default=1, help="Run Random Forest baseline (1/0)")
    ap.add_argument("--run_cnn", type=int, default=1, help="Run CNN (1/0)")
    ap.add_argument("--run_cnn_lstm", type=int, default=1, help="Run CNN-LSTM (1/0)")

    # Match FL-like defaults
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--lstm_dim", type=int, default=128)
    ap.add_argument("--downsample", type=int, default=2, help=">1 to stride time axis (e.g., 2)")
    ap.add_argument("--mixed_precision", type=int, default=1, help="AMP on CUDA only")
    ap.add_argument("--compile", type=int, default=1, help="torch.compile (CUDA only here)")
    ap.add_argument("--run_name", type=str, default="CL", help="Label for this run")
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    set_seed(args.seed)

    # run folder + config
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(f"runs/{args.run_name}_{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # print what we find
    check_files(args.data_dir)

    # Device selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"))

    # make compile & amp choices safe:
    if device.type != "cuda":
        if args.compile:
            print("note: compile requested but running on CPU -> disabling compile (C++ toolchain required).")
        if args.mixed_precision:
            print("note: AMP requested but running on CPU -> disabling AMP.")
    amp_ok = bool(args.mixed_precision) and device.type == "cuda"

    # RF (features)
    if args.run_rf:
        rf_csv = os.path.join(args.data_dir, "wesad_ml_features.csv")
        run_rf_save(rf_csv, run_dir)

    # Deep models (raw windows)
    if args.run_cnn or args.run_cnn_lstm:
        X, y, groups = load_bimodal(args.data_dir, downsample=args.downsample)
        if args.run_cnn:
            train_eval_dl_save("cnn", X, y, groups, args, device, n_classes=3, run_dir=run_dir)
        if args.run_cnn_lstm:
            train_eval_dl_save("cnn_lstm", X, y, groups, args, device, n_classes=3, run_dir=run_dir)


if __name__ == "__main__":
    main()

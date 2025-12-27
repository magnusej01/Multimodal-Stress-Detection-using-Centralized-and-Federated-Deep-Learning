import argparse
import json, csv, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from .models import FastCNN1D, CNNLSTM
from .data import load_bimodal, subject_indices, make_loader


def set_seed(s: int):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def build_model(name, in_ch, n_classes, width=128, dropout=0.1, lstm_dim=128):
    if name == "cnn":
        return FastCNN1D(in_ch, n_classes, width=width, dropout=dropout)
    elif name == "cnn_lstm":
        return CNNLSTM(in_ch, n_classes, width=width, dropout=dropout, lstm_dim=lstm_dim)
    else:
        raise ValueError("model must be 'cnn' or 'cnn_lstm'")


def group_subjects_to_clients(unique_sids, num_clients):
    """Round-robin assign subjects to clients."""
    unique_sids = list(unique_sids)
    groups = [[] for _ in range(num_clients)]
    for i, sid in enumerate(unique_sids):
        groups[i % num_clients].append(sid)
    return groups


def evaluate_on_indices(model, X, y, idx, device, batch_size, return_probs=False):
    """Return acc, macro-F1, yt, yp, (proba) for a given index set."""
    model.eval()
    loader = make_loader(X, y, idx, batch_size, device, shuffle=False, workers=0)
    preds, targs, probas = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            p = logits.argmax(1).cpu().numpy()
            preds.append(p)
            targs.append(yb.numpy())
            if return_probs:
                pr = torch.softmax(logits, dim=1).cpu().numpy()
                probas.append(pr)
    yp = np.concatenate(preds) if preds else np.array([], dtype=int)
    yt = np.concatenate(targs) if targs else np.array([], dtype=int)
    acc = accuracy_score(yt, yp) if yt.size else 0.0
    f1m = f1_score(yt, yp, average="macro", zero_division=0) if yt.size else 0.0
    if return_probs:
        n_classes = int(y.max()) + 1
        proba = np.concatenate(probas) if probas else np.zeros((0, n_classes), dtype=float)
        return acc, f1m, yt, yp, proba
    return acc, f1m, yt, yp


def prob_metrics(yt, proba, n_classes):
    """Compute macro ROC-AUC (ovr) and per-class PR-AUC (+ macro)."""
    if len(yt) == 0 or proba.size == 0:
        return {
            "roc_auc_macro": 0.0,
            "pr_auc_macro": 0.0,
            "pr_auc_per_class": {i: 0.0 for i in range(n_classes)},
        }
    Yb = np.eye(n_classes, dtype=int)[yt]
    try:
        roc_macro = roc_auc_score(Yb, proba, average="macro", multi_class="ovr")
    except Exception:
        roc_macro = 0.0
    pr_per = {}
    for k in range(n_classes):
        try:
            pr_per[k] = average_precision_score(Yb[:, k], proba[:, k])
        except Exception:
            pr_per[k] = 0.0
    pr_macro = float(np.mean(list(pr_per.values()))) if pr_per else 0.0
    return {
        "roc_auc_macro": float(roc_macro),
        "pr_auc_macro": pr_macro,
        "pr_auc_per_class": {int(k): float(v) for k, v in pr_per.items()},
    }


def fedavg(state_dicts, weights=None):
    """Average model parameters across clients."""
    if len(state_dicts) == 0:
        return {}
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)
    total = sum(weights)
    avg = None
    for sd, w in zip(state_dicts, weights):
        w = w / total if total > 0 else 0.0
        if avg is None:
            avg = {k: v.clone().float() * w for k, v in sd.items()}
        else:
            for k in avg:
                avg[k] += sd[k].float() * w
    return {k: v for k, v in (avg or {}).items()}


def local_train(model, X, y, idx, device, lr, weight_decay, batch_size, epochs, mixed_precision):
    from torch import nn
    from .data import class_weights, make_loader

    n_classes = int(y.max()) + 1
    loader = make_loader(X, y, idx, batch_size, device, shuffle=True, workers=0)
    weights = class_weights(y[idx], n_classes, device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    amp_ok = mixed_precision and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_ok)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad(set_to_none=True)
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_ok)
            with ctx:
                loss = criterion(model(xb), yb)
            if amp_ok:
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                optim.step()


def run_one_model(model_name, X, y, groups, args, base_run_dir: Path, device):
    n_classes = int(y.max()) + 1
    in_ch = X.shape[1]
    sids = np.unique(groups)

    # 80/20 SUBJECT SPLIT 
    np.random.seed(args.seed)
    n_test = max(1, int(0.2 * len(sids)))
    test_sids = np.random.choice(sids, n_test, replace=False)
    train_sids = [s for s in sids if s not in test_sids]

    train_mask = np.isin(groups, train_sids)
    test_mask = np.isin(groups, test_sids)

    X_tr, y_tr, groups_tr = X[train_mask], y[train_mask], groups[train_mask]
    test_idx = np.where(test_mask)[0]

    print("\n=== MODEL:", model_name, "===")
    print(f"[DEBUG] Train subjects ({len(train_sids)}): {train_sids}")
    print(f"[DEBUG] Test subjects ({len(test_sids)}): {test_sids}")
    print(f"[DEBUG] Train windows: {len(y_tr)} | Test windows: {len(test_idx)}")

    # assign training subjects to clients 
    client_sid_groups = group_subjects_to_clients(train_sids, num_clients=args.clients)
    for i, sids_in_c in enumerate(client_sid_groups, 1):
        print(f"  Client {i} subjects: {sids_in_c}")

    # model 
    global_model = build_model(model_name, in_ch=in_ch, n_classes=n_classes, width=128, dropout=0.10, lstm_dim=128).to(device)
    print(f"Model: {model_name} | Clients: {args.clients} | Rounds: {args.rounds}")

    per_round = []
    best_f1, best_round, best_state = -1.0, -1, None

    # federated rounds 
    for r in range(1, args.rounds + 1):
        client_states, client_weights = [], []
        w0 = {k: v.clone() for k, v in global_model.state_dict().items()}

        for sid_list in client_sid_groups:
            idxs = [subject_indices(groups_tr, sid) for sid in sid_list]
            if len(idxs) == 0:
                continue
            idx = np.concatenate(idxs)
            m = build_model(model_name, in_ch=in_ch, n_classes=n_classes).to(device)
            m.load_state_dict(w0, strict=True)
            local_train(
                model=m, X=X_tr, y=y_tr, idx=idx, device=device,
                lr=args.lr, weight_decay=args.weight_decay,
                batch_size=args.batch_size, epochs=args.local_epochs,
                mixed_precision=bool(args.mixed_precision),
            )
            client_states.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
            client_weights.append(float(len(idx)))

        # aggregate → update global
        w_avg = fedavg(client_states, client_weights)
        global_model.load_state_dict(w_avg, strict=True)

        # per-round eval 
        acc, f1m, yt, yp = evaluate_on_indices(global_model, X, y, test_idx, device, args.batch_size)
        print(f"--- Round {r}/{args.rounds} --- Global eval (80/20) -> acc={acc:.3f}  F1={f1m:.3f}")

        per_round.append({"round": r, "acc": acc, "f1": f1m})
        if f1m > best_f1:
            best_f1, best_round = f1m, r
            best_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}

    # save per-round CSV 
    run_dir = base_run_dir / f"model={model_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "per_round.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["round", "acc", "f1"])
        w.writeheader(); w.writerows(per_round)

    # final eval 
    print("\n================ FINAL EVALUATION ================\n")
    if best_state is not None:
        print(f">>> Restoring BEST global model from round {best_round} (F1={best_f1:.3f})")
        global_model.load_state_dict(best_state, strict=True)

    acc, f1m, yt, yp, proba = evaluate_on_indices(global_model, X, y, test_idx, device, args.batch_size, return_probs=True)
    print(f"\nGlobal (80/20 split) -> acc={acc:.3f}  F1={f1m:.3f}")
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    rep = classification_report(yt, yp, target_names=["Relaxed", "Stress", "Amusement"], digits=3)
    print("\nConfusion matrix (rows=true, cols=pred):\n", cm)
    print("\nClassification report:\n", rep)

    np.savetxt(run_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    with open(run_dir / "classification_report.txt", "w") as f:
        f.write(rep)

    pm = prob_metrics(yt, proba, n_classes)
    summary = {
        "acc": float(acc),
        "macro_f1": float(f1m),
        "best_round": int(best_round),
        "best_round_f1": float(best_f1),
        "roc_auc_macro": pm["roc_auc_macro"],
        "pr_auc_macro": pm["pr_auc_macro"],
        "pr_auc_per_class": pm["pr_auc_per_class"],
        "train_subjects": list(train_sids),
        "test_subjects": list(test_sids),
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser("Federated WESAD — 80/20 Subject Split")
    ap.add_argument("--data_dir", type=str, default="C:\\Users\\magnu\\OneDrive - Kristiania\\Autum 2025\\AI Healthcare\\WESAD\\processed_wesad_bimodal")
    ap.add_argument("--models", choices=["cnn", "cnn_lstm", "both"], default="cnn")
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--local_epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--downsample", type=int, default=2)
    ap.add_argument("--mixed_precision", type=int, default=1)
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--run_name", type=str, default="FL_80_20")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base_run_dir = Path(f"runs/{args.run_name}_{stamp}")
    base_run_dir.mkdir(parents=True, exist_ok=True)
    with open(base_run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"))

    X, y, groups = load_bimodal(args.data_dir, downsample=args.downsample)

    for m in (["cnn", "cnn_lstm"] if args.models == "both" else [args.models]):
        run_one_model(m, X, y, groups, args, base_run_dir, device)


if __name__ == "__main__":
    main()

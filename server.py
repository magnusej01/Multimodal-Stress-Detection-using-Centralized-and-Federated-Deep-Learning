# wesadfl/server.py
import copy
import numpy as np
import torch

def fedavg(ckpts_and_counts):
    """weighted average of state_dicts: [(state_dict, num_samples), ...]"""
    total = sum(n for _, n in ckpts_and_counts)
    avg = None
    for sd, n in ckpts_and_counts:
        w = n / total
        if avg is None:
            avg = {k: v.clone().float() * w for k, v in sd.items()}
        else:
            for k in avg:
                avg[k] += sd[k].float() * w
    return {k: v for k, v in avg.items()}

def evaluate_global(model, X, y, idx, device, batch_size, make_loader_fn):
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
    loader = make_loader_fn(X, y, idx, batch_size, device, shuffle=False, workers=0)
    model.eval(); preds, targs = [], []
    with torch.no_grad():
        for xb, yb in loader:
            p = model(xb.to(device)).argmax(1).cpu().numpy()
            preds.append(p); targs.append(yb.numpy())
    yp = np.concatenate(preds); yt = np.concatenate(targs)
    acc = accuracy_score(yt, yp); f1m = f1_score(yt, yp, average="macro")
    return acc, f1m, yt, yp

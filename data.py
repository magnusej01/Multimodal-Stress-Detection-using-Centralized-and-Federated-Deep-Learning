import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight

def map_to_3class(y4):
    y = np.empty_like(y4)
    y[(y4==1) | (y4==4)] = 0
    y[(y4==2)] = 1
    y[(y4==3)] = 2
    return y.astype(np.int64)

class WESADDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

def load_bimodal(data_dir, downsample=1):
    Xw = np.load(os.path.join(data_dir, "wesad_cnn_wrist_X.npy"))  # (N,T,Cw)
    Xc = np.load(os.path.join(data_dir, "wesad_cnn_chest_X.npy"))  # (N,T,Cc)
    y4 = np.load(os.path.join(data_dir, "wesad_cnn_y.npy"))        # (N,)
    meta = pd.read_csv(os.path.join(data_dir, "wesad_window_meta.csv"))
    groups = meta["subject"].values
    X = np.concatenate([Xw, Xc], axis=2) if Xc.shape[2] > 0 else Xw
    X = np.transpose(X, (0,2,1)).astype(np.float32)  # (N,C,T)
    if downsample > 1:
        X = X[..., ::downsample]
    y = map_to_3class(y4)
    return X, y, groups

def subject_indices(groups, sid):
    idx = np.where(groups == sid)[0]
    return idx

def make_loader(X, y, idx, batch_size, device, shuffle=True, workers=0):
    return DataLoader(
        WESADDataset(X[idx], y[idx]),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=(device.type=="cuda"),
        persistent_workers=(workers>0),
    )

def class_weights(y, n_classes, device):
    classes = np.arange(n_classes)
    w = compute_class_weight("balanced", classes=classes, y=y)
    return torch.tensor(w, dtype=torch.float32, device=device)

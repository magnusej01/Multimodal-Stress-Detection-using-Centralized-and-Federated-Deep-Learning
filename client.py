import torch
from torch import nn
from .data import make_loader, class_weights

def local_train(model, X, y, idx, device, lr, weight_decay, batch_size, epochs, mixed_precision):
    n_classes = int(max(y)+1)
    loader = make_loader(X, y, idx, batch_size, device, shuffle=True, workers=0)
    weights = class_weights(y[idx], n_classes, device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    amp_ok = mixed_precision and (device.type=="cuda")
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
                scaler.scale(loss).backward(); scaler.step(optim); scaler.update()
            else:
                loss.backward(); optim.step()

    # return weights and sample count for FedAvg
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, len(idx)

import sys, copy, os
import numpy as np
import torch
import torch.nn as nn
from data import prepare, RUL_CAP


class Block(nn.Module):
    def __init__(self, cin, cout, dilation, k=3, p=0.1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)
        self.drop = nn.Dropout(p)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        out = nn.functional.pad(x, (self.pad, 0))
        out = self.drop(torch.relu(self.conv(out)))
        return torch.relu(out + self.res(x))


class TCN(nn.Module):
    def __init__(self, n_in, hidden=64, levels=3, n_out=1):
        super().__init__()
        layers, c = [], n_in
        for i in range(levels):
            layers.append(Block(c, hidden, 2 ** i))
            c = hidden
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):                    
        h = self.net(x.transpose(1, 2))
        return self.head(h[:, :, -1])


import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from metrics import nasa_score


def predict(model, X):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        x = torch.from_numpy(X)
        if device.type == "cpu":
            return model(x).squeeze(1).numpy() * RUL_CAP
        return np.concatenate([model(b.to(device)).squeeze(1).cpu().numpy()
                               for b in x.split(1024)]) * RUL_CAP


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run(fd, seed=42, epochs=30, batch=256, *, device="cpu",
        output_root="runs", checkpoint_root="checkpoints",
        validation_only=False, _data=None):
    if epochs < 1 or batch < 1:
        raise ValueError("epochs and batch must be positive")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output_root = Path(output_root)
    pred_dir = output_root / "point_tcn"
    metric_dir = output_root / "point_tcn_metrics"
    ckpt_dir = Path(checkpoint_root) / "point_tcn"
    name = f"{fd}_seed{seed}"
    val_path = pred_dir / f"{name}_val.npz"
    test_path = pred_dir / f"{name}.npz"
    ckpt_path = ckpt_dir / f"{name}.pt"
    metric_path = metric_dir / f"{name}_metrics.json"
    # Never silently overwrite saved experiments.
    targets = [val_path, ckpt_path, metric_path]
    if not validation_only:
        targets.append(test_path)
    for target in targets:
        if target.exists():
            raise FileExistsError(f"Existing artifact: {target}; use separate output/checkpoint roots")
    torch.manual_seed(seed); np.random.seed(seed)
    d = prepare(fd) if _data is None else _data
    model = TCN(d["Xtr"].shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, y = torch.from_numpy(d["Xtr"]), torch.from_numpy(d["ytr"] / RUL_CAP)
    best, best_state, best_epoch = float("inf"), None, None
    history = []
    config = dict(subset=fd, seed=seed, epochs=epochs, batch=batch,
                  hidden=64, levels=3, dropout=0.1, lr=1e-3, device=str(device),
                  validation_only=validation_only)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X))
        total_loss = 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(X[idx].to(device)).squeeze(1), y[idx].to(device))
            loss.backward(); opt.step()
            total_loss += loss.item() * len(idx)
        val_pred = predict(model, d["Xva"])
        v = rmse(val_pred, d["yva"])
        score = float(nasa_score(d["yva"], val_pred))
        if not np.isfinite(v) or not np.isfinite(score):
            raise ValueError("Non-finite validation metric")
        history.append(dict(epoch=ep, train_mse=total_loss/len(X), val_rmse=v, val_nasa_score=score))
        if v < best:
            best, best_epoch = v, ep
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"{fd} epoch {ep:2d} val_rmse {v:.2f}")
    model.load_state_dict(best_state)
    mean_v = predict(model, d["Xva"])
    record = dict(config=config, best_epoch=best_epoch, best_val_rmse=best,
                  val_nasa_score=float(nasa_score(d["yva"], mean_v)), history=history)
    for folder in (pred_dir, ckpt_dir, metric_dir):
        folder.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=best_state, config=config, best_epoch=best_epoch), ckpt_path)
    np.savez(val_path, y_true=d["yva"], mean=mean_v,
             lower=np.full_like(mean_v, np.nan), upper=np.full_like(mean_v, np.nan),
             unit=d["uva"], subset=fd)
    if not validation_only:
        mean = predict(model, d["Xte"])
        record.update(test_rmse=rmse(mean, d["yte"]), test_nasa_score=float(nasa_score(d["yte"], mean)))
        np.savez(test_path, y_true=d["yte"], mean=mean,
                 lower=np.full_like(mean, np.nan), upper=np.full_like(mean, np.nan), subset=fd)
    metric_path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{fd} best val_rmse {best:.2f} | checkpoint {ckpt_path}")


def smoke_test(device):
    # Synthetic arrays only; no C-MAPSS data or existing prediction files touched.
    rng = np.random.default_rng(42)
    d = dict(Xtr=rng.normal(size=(8, 30, 14)).astype(np.float32),
             ytr=np.full(8, 50, dtype=np.float32),
             Xva=rng.normal(size=(4, 30, 14)).astype(np.float32),
             yva=np.full(4, 50, dtype=np.float32), uva=np.arange(4))
    with TemporaryDirectory() as root:
        root = Path(root)
        run("FD001", epochs=1, batch=4, device=device, output_root=root/"runs",
            checkpoint_root=root/"checkpoints", validation_only=True, _data=d)
        ckpt = torch.load(root/"checkpoints/point_tcn/FD001_seed42.pt", map_location="cpu", weights_only=True)
        model = TCN(14)
        model.load_state_dict(ckpt["state_dict"])
        assert predict(model, d["Xva"]).shape == (4,)
        assert (root/"runs/point_tcn_metrics/FD001_seed42_metrics.json").is_file()
        assert not (root/"runs/point_tcn/FD001_seed42.npz").exists()
    print(f"SMOKE PASSED: {device}; forward/backward, checkpoint reload, metrics and validation export")
    if device == "cuda":
        print(torch.cuda.get_device_name(0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fd", nargs="?", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output-root", default="runs")
    p.add_argument("--checkpoint-root", default="checkpoints")
    p.add_argument("--validation-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    a = p.parse_args()
    if a.smoke_test:
        smoke_test(a.device)
    else:
        run(a.fd, a.seed, a.epochs, a.batch, device=a.device,
            output_root=a.output_root, checkpoint_root=a.checkpoint_root,
            validation_only=a.validation_only)

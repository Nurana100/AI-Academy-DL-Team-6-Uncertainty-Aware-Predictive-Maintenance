"""Post-hoc, validation-only Point TCN hyperparameter screening.

Place this file in src/ and run from the repository root.
Uses the existing team data.prepare() and TCN class. No test predictions,
test metrics, model checkpoints, or existing run files are written.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SEED = 42
BATCH = 256
CANDIDATES = (
    {"name": "baseline", "hidden": 64, "lr": 0.001},
    {"name": "lower_lr", "hidden": 64, "lr": 0.0005},
    {"name": "smaller_hidden", "hidden": 32, "lr": 0.001},
)
OUTPUT = Path("runs/tuning_point_tcn")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summarize(rows):
    """Rank configurations by equally weighted RMSE across all four subsets."""
    results = []
    for cfg in CANDIDATES:
        group = [r for r in rows if r["name"] == cfg["name"]]
        if sorted(r["subset"] for r in group) != list(SUBSETS):
            raise ValueError("A complete summary requires exactly one run per candidate and subset.")
        mean = sum(r["best_val_rmse"] for r in group) / len(SUBSETS)
        results.append({**cfg, "mean_val_rmse": mean,
                        **{r["subset"]: r["best_val_rmse"] for r in group}})
    return sorted(results, key=lambda r: (r["mean_val_rmse"], r["name"]))


def train_one(data, cfg, epochs, device, torch, np, TCN, cap, nasa_score):
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    X = torch.from_numpy(data["Xtr"])
    y = torch.from_numpy(data["ytr"] / cap)
    Xv = torch.from_numpy(data["Xva"])
    yv = data["yva"].astype(np.float64)
    model = TCN(X.shape[2], hidden=cfg["hidden"], levels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best, history = None, []
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(X)).split(BATCH):
            optimizer.zero_grad()
            pred = model(X[idx].to(device)).squeeze(1)
            loss = torch.nn.functional.mse_loss(pred, y[idx].to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(idx)
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([
                model(chunk.to(device)).squeeze(1).cpu().numpy()
                for chunk in Xv.split(1024)
            ]).astype(np.float64) * cap
        rmse = float(np.sqrt(np.mean((pred - yv) ** 2)))
        nasa = float(nasa_score(yv, pred))
        metrics = {"epoch": ep, "train_mse": total / len(X),
                   "val_rmse": rmse, "val_nasa_score": nasa}
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("Non-finite training or validation metric")
        history.append(metrics)
        if best is None or rmse < best["val_rmse"]:
            best = metrics
        print(f"    epoch {ep:02d}/{epochs}: val RMSE {rmse:.4f}", flush=True)
    return {"best_epoch": best["epoch"], "best_val_rmse": best["val_rmse"],
            "val_nasa_score_at_best": best["val_nasa_score"],
            "seconds": round(time.perf_counter() - t0, 2), "history": history}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the fixed protocol without importing PyTorch or writing files")
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    protocol = {"study": "post_hoc_validation_only_point_tcn",
                "subsets": list(SUBSETS), "candidates": list(CANDIDATES),
                "data_seed": 42, "model_seed": SEED, "batch": BATCH,
                "epochs": args.epochs, "levels": 3, "dropout": 0.1,
                "objective": "mean of four best validation RMSEs, equal subset weights",
                "test_evaluation": False}
    if args.dry_run:
        print(json.dumps(protocol, indent=2))
        print(f"{len(SUBSETS) * len(CANDIDATES)} runs; outputs only in {OUTPUT}")
        return
    import torch
    import numpy as np
    import pandas as pd
    import sklearn
    from data import prepare, RUL_CAP
    from train_point import TCN
    from metrics import nasa_score

    if not Path("src/data.py").is_file():
        p.error("Run from the project root, with this script in src/")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available; use --device cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    protocol.update(device=str(device), torch_version=str(torch.__version__),
                    numpy_version=np.__version__, pandas_version=pd.__version__,
                    sklearn_version=sklearn.__version__,
                    code_sha256={str(f): sha(f) for f in (
                        Path("src/data.py"), Path("src/train_point.py"),
                        Path("src/metrics.py"), Path(__file__))},
                    train_sha256={fd: sha(Path(f"data/CMAPSS/train_{fd}.txt"))
                                  for fd in SUBSETS})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
            raise RuntimeError(f"{manifest} differs. Resume with identical arguments, "
                               "versions, and sources; do not mix study protocols.")
    else:
        if any(OUTPUT.iterdir()):
            raise RuntimeError(f"{OUTPUT} already contains unrecognized artifacts")
        write_json(manifest, protocol)
    rows = []
    for fd in SUBSETS:
        data = None
        for cfg in CANDIDATES:
            path = OUTPUT / f"{fd}_{cfg['name']}.json"
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
                if result["subset"] != fd or any(result[k] != v for k, v in cfg.items()):
                    raise RuntimeError(f"Inconsistent existing result: {path}")
                print(f"RESUME {path.name}: {result['best_val_rmse']:.4f}", flush=True)
            else:
                if data is None:
                    # Team's shared prepare() loads all splits; only the four
                    # train/validation arrays below are passed into optimization.
                    d = prepare(fd, seed=42)
                    if not set(d["tr_units"]).isdisjoint(d["va_units"]):
                        raise RuntimeError("Train/validation engine overlap")
                    data = {k: d[k] for k in ("Xtr", "ytr", "Xva", "yva")}
                    del d
                print(f"START {fd} {cfg['name']} ({device})", flush=True)
                result = dict(subset=fd, **cfg, model_seed=SEED, epochs= args.epochs,
                              **train_one(data, cfg, args.epochs, device, torch, np,
                                          TCN, RUL_CAP, nasa_score))
                write_json(path, result)
            rows.append({k: v for k, v in result.items() if k != "history"})
            write_csv(OUTPUT / "per_run.csv", rows)
    ranking = summarize(rows)
    write_csv(OUTPUT / "summary.csv", ranking)
    write_json(OUTPUT / "selection.json",
               {"selected": ranking[0], "validation_only": True,
                "not_a_new_final_test_result": True,
                "original_frozen_experiments_unchanged": True})
    print("\nAll 12 runs complete. Validation ranking:")
    for result in ranking:
        print(f"{result['name']:18s} mean validation RMSE: {result['mean_val_rmse']:.4f}")
    print(f"Saved: {OUTPUT / 'summary.csv'}")


if __name__ == "__main__":
    main()

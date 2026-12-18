import csv
from pathlib import Path
import numpy as np
from metrics import rmse, nasa_score

ROOT = Path("runs/baseline_final_test")
MODELS = {
    "point_tcn": Path("runs/point_tcn"),
    "lstm": ROOT / "lstm",
    "gradient_boosting": ROOT / "gradient_boosting",
}

rows = []

for fd in ("FD001", "FD002", "FD003", "FD004"):
    with np.load(MODELS["point_tcn"] / f"{fd}_seed42.npz") as ref:
        reference_y = ref["y_true"].reshape(-1)

    for model, path in MODELS.items():
        with np.load(path / f"{fd}_seed42.npz") as data:
            y = data["y_true"].reshape(-1)
            pred = data["mean"].reshape(-1)

        assert np.array_equal(y, reference_y)
        assert y.shape == pred.shape
        assert np.isfinite(pred).all()

        y = y.astype(np.float64)
        pred = pred.astype(np.float64)

        rows.append({
            "model": model,
            "subset": fd,
            "seed": 42,
            "n_samples": len(y),
            "rmse": rmse(y, pred),
            "nasa_score": nasa_score(y, pred),
        })

with (ROOT / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Verified all 12 model-subset results.")
print("Test labels match across all three models.")

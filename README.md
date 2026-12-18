# Uncertainty-Aware Predictive Maintenance

Probabilistic Temporal Convolutional Networks that predict the Remaining Useful Life (RUL) of turbofan engines as a distribution, then simulate maintenance policies that minimise expected cost.

**Team 6** | **Track 2: Applied research** | DLE-AI-202 Deep Learning, AI Academy (Cohort II 2026) | Tag: `v1.0-final`

## Quick start

```bash
git clone https://github.com/Nurana100/uncertainty-aware-predictive-maintenance
cd uncertainty-aware-predictive-maintenance
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1

# Install PyTorch (pick one), then the rest
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu     # laptop (CPU)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # server (CUDA 12.8)
pip install -r requirements.txt
```

## Reproducing the headline results

```bash
bash reproduce.sh
```

This rebuilds all result tables and figures from the saved predictions in `runs/`. It does not retrain any model and needs neither a GPU nor the dataset. The generated tables are written to `report/tables/` and the figures to `report/figures/`.

## Data

NASA C-MAPSS turbofan engine degradation simulation (FD001-FD004). The dataset is needed for retraining, for `python src/data.py` and for the data tests in `tests/test_data.py`, but not for `reproduce.sh`.

```
# Download and unzip into data/CMAPSS/
https://data.nasa.gov/docs/legacy/CMAPSSData.zip
```

The `data/` folder is not tracked by Git. The NASA portal does not state a licence for this dataset; we use it for non-commercial academic work.

## Approach

- **Data:** engine-level train/validation split (seed 42), per-operating-condition scaling, 30-cycle windows, RUL capped at 125.
- **Models:** Point TCN, plus LSTM and Gradient Boosting reference baselines (single-seed validation and test results).
- **Uncertainty:** Gaussian and quantile TCN heads, deep ensembles (M=3 and M=5), and split conformal calibration (conformalised quantile regression for the quantile head).
- **Decision simulation:** point-threshold, lower-bound and probability-rule maintenance policies under an illustrative failure/service cost model.
- **Evaluation:** RUL RMSE, NASA score, 90% interval coverage and width, expected maintenance cost.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Source code (data, models, training, calibration, decision simulation, evaluation) |
| `runs/` | Saved predictions and metric logs from all experiments |
| `runs/tuning_point_tcn/` | Supplementary validation-only Point TCN tuning (3 configurations, single seed, 10 epochs); the default configuration was kept and no reported result changed |
| `report/` | IEEE paper (`report.tex`, `report.pdf`), tables and figures |
| `presentation/` | Slides |
| `tests/` | Unit tests (run with `pytest`; also run by CI on every push) |
| `reproduce.sh` | One-command rebuild of tables and figures |
| `contribution_report.pdf` | Contribution report |
| `runs/baseline_final_test/` | Supplementary seed-42 baseline predictions and evaluation results |

Training scripts: `src/run_batch.py` (point, Gaussian, quantile, ensemble), `src/train_lstm.py`, `src/train_gb.py`.

## Team

| Module | Owner |
|---|---|
| Data | Aliyeva, Nurana |
| Models | Mehdiyev, Huseynali |
| Uncertainty | Bayramov, Baylar |
| Decision simulation | Valishov, Araz |
| Evaluation, writing, repo | Nematzada, Farah |
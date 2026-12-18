#!/usr/bin/env bash
# Rebuild every result table and figure from the saved predictions in runs/ (no GPU, data or retraining).
set -euo pipefail
cd "$(dirname "$0")"
python src/calibrate.py
python src/run_decision_all.py
python src/evaluate.py
python src/ablation.py
python src/decision_report.py
python src/summarize_baseline_final.py

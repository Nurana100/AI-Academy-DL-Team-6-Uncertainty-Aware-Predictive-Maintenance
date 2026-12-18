# AI Academy | DL Team 6 — Uncertainty-Aware Predictive Maintenance

**Probabilistic Deep Learning for Remaining Useful Life Prediction and Maintenance Decision-Making**

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)](https://pytorch.org/)
[![Research](https://img.shields.io/badge/Track-Applied%20Research-purple)]()
[![Status](https://img.shields.io/badge/Status-v1.0--final-success)]()

**AI Academy · Deep Learning (Cohort II 2026) · Team 6 · Track 2: Applied Research**

---

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Models](#models)
- [Uncertainty Estimation](#uncertainty-estimation)
- [Maintenance Decision Simulation](#maintenance-decision-simulation)
- [Experimental Results](#experimental-results)
- [Evaluation Metrics](#evaluation-metrics)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Reproducing Results](#reproducing-results)
- [Limitations](#limitations)
- [Team](#team)
- [References](#references)

## Overview

Predictive maintenance aims to estimate the Remaining Useful Life (RUL) of equipment so that maintenance can be scheduled before unexpected failures occur.

This project investigates uncertainty-aware RUL prediction for turbofan engines using the NASA C-MAPSS dataset. Rather than producing only a single prediction, the proposed approach estimates predictive distributions and prediction intervals, allowing uncertainty to be considered in subsequent maintenance decisions.

The project evaluates predictive accuracy, uncertainty estimation and calibration, and the impact of different maintenance policies across four C-MAPSS subsets: FD001, FD002, FD003 and FD004.

## Project Objectives

- Develop deep learning models for turbofan engine Remaining Useful Life prediction.
- Compare point prediction and probabilistic prediction approaches.
- Quantify predictive uncertainty using Gaussian and quantile-based models.
- Investigate deep ensembles as an uncertainty estimation technique.
- Apply split conformal calibration to prediction intervals.
- Evaluate maintenance policies using uncertainty-aware predictions.
- Analyse the trade-off between prediction accuracy, interval reliability and maintenance cost.

## Dataset

The project uses the **NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset.

The dataset contains simulated turbofan engine degradation trajectories under different operating conditions and fault modes.

| Subset | Operating Conditions | Fault Modes |
|---|---|---|
| FD001 | 1 | 1 |
| FD002 | 6 | 1 |
| FD003 | 1 | 2 |
| FD004 | 6 | 2 |

**Preprocessing:**

- Engine-level training and validation split using seed 42.
- Operating-condition-aware sensor scaling.
- Sliding-window input sequences of 30 cycles.
- RUL targets capped at 125 cycles.
- Training and validation separation at engine level to prevent engine-level data leakage.

**Dataset:** [NASA C-MAPSS Download](https://data.nasa.gov/docs/legacy/CMAPSSData.zip)

After downloading, extract the dataset into `data/CMAPSS/`.

The `data/` directory is not tracked by Git. The dataset is required for retraining and data-related tests, but not for reproducing the saved experimental results.

## Methodology

The project follows four main stages:

1. Data preprocessing and temporal window generation.
2. RUL model development and evaluation.
3. Predictive uncertainty estimation and conformal calibration.
4. Maintenance policy simulation and cost evaluation.

### Models

The following model families are investigated:

| Model | Description |
|---|---|
| Point TCN | Predicts a single RUL value |
| Gaussian TCN | Predicts a Gaussian distribution through its mean and uncertainty scale |
| Quantile TCN | Predicts the 5th, 50th and 95th conditional quantiles |
| Gaussian Ensemble | Combines multiple independently trained Gaussian TCN models |
| LSTM | Recurrent neural network reference baseline |
| Gradient Boosting | Tree-based regression reference baseline |

The main deep learning architecture is a Temporal Convolutional Network (TCN) with residual convolutional blocks, causal padding and dilated convolutions.

### Uncertainty Estimation

Two probabilistic prediction approaches are evaluated:

**Gaussian prediction**

The Gaussian TCN estimates a predictive mean and standard deviation. Nominal 90% prediction intervals are constructed using the predicted distribution.

**Quantile regression**

The Quantile TCN estimates the 5th, 50th and 95th conditional quantiles using quantile loss.

**Deep ensembles**

Multiple independently trained Gaussian TCN models are combined to investigate ensemble-based predictive uncertainty. Ensemble sizes of M=3 and M=5 are evaluated.

### Conformal Calibration

Split conformal calibration is used to adjust predictive intervals toward the nominal 90% coverage target.

A separate validation calibration subset is used to calculate nonconformity scores and determine the calibration correction.

Gaussian and quantile models use their respective calibration scores. For the quantile model, conformalised quantile regression is applied.

### Maintenance Decision Simulation

The project compares three maintenance policies:

- **Point-threshold policy:** Uses the predicted RUL value.
- **Lower-bound policy:** Uses the lower prediction interval bound.
- **Probability-based policy:** Uses estimated failure probability.

The policies are evaluated under an illustrative failure and service cost model to investigate how uncertainty estimates can influence maintenance decisions.

## Experimental Setup

| Experiment | Configuration |
|---|---|
| Dataset | NASA C-MAPSS FD001–FD004 |
| Window length | 30 cycles |
| Maximum RUL | 125 cycles |
| Train/validation split | Engine-level, seed 42 |
| Point, Gaussian and Quantile TCN | 5 seeds (42–46) |
| Gaussian ensembles | 3 outer seeds (42–44) |
| Ensemble-size ablation | M=3 and M=5 |
| LSTM and Gradient Boosting | Supplementary seed-42 baselines |
| Target interval coverage | 90% |

The LSTM and Gradient Boosting evaluations are supplementary single-seed baselines. They are not directly comparable in statistical reliability to the multi-seed TCN experiments.

## Experimental Results

### Supplementary Baseline Comparison

The following table presents mean test performance across FD001–FD004 for the supplementary seed-42 baselines and the Point TCN reference.

| Model | Mean RMSE | Mean NASA Score |
|---|---:|---:|
| Point TCN | 17.85 | 1469.61 |
| LSTM | 14.24 | 719.53 |
| Gradient Boosting | 13.63 | 650.99 |

Lower values indicate better performance for both metrics.

Gradient Boosting achieved the lowest unweighted mean RMSE and NASA score among these three models. However, these supplementary comparisons use a single seed and should not be interpreted as statistically conclusive rankings.

Detailed results for probabilistic models, uncertainty calibration, ensemble ablations and maintenance policies are provided in the final research paper.

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| RMSE | Measures prediction error in RUL cycles |
| NASA Score | Measures asymmetric RUL prediction penalties |
| PICP | Measures empirical prediction interval coverage |
| MPIW | Measures mean prediction interval width |
| Maintenance Cost | Measures simulated maintenance policy cost |

The uncertainty experiments target nominal 90% prediction interval coverage. Both coverage and interval width are considered when evaluating interval quality.

## Repository Structure

```text
AI-Academy-DL-Team-6-Uncertainty-Aware-Predictive-Maintenance/
│
├── .github/
│   └── workflows/              # CI workflows
│
├── presentation/               # Project presentation
│
├── report/
│   ├── report.tex              # Main research paper
│   ├── report.pdf              # Compiled final report
│   ├── sections/               # Paper sections
│   ├── tables/                 # Experimental result tables
│   └── figures/                # Research figures
│
├── runs/
│   ├── baseline_final_test/    # Supplementary baseline results
│   ├── tuning_point_tcn/       # Point TCN tuning experiments
│   └── ...                     # Saved predictions and metrics
│
├── slurm/                      # HPC/Slurm helper scripts
├── src/                        # Data, models, training and evaluation
├── tests/                      # Unit tests
│
├── contribution_report.tex     # Team contribution report source
├── README.md
├── requirements.txt
├── reproduce.sh
└── pytest.ini
```

### Main Training Scripts

- `src/run_batch.py` — Point, Gaussian, Quantile and Ensemble TCN experiments.
- `src/train_lstm.py` — LSTM baseline training.
- `src/train_gb.py` — Gradient Boosting baseline training.
- `reproduce.sh` — Rebuilds result tables and figures from saved predictions.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Nurana100/AI-Academy-DL-Team-6-Uncertainty-Aware-Predictive-Maintenance.git

cd AI-Academy-DL-Team-6-Uncertainty-Aware-Predictive-Maintenance
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate.bat
```

**Linux:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the appropriate PyTorch build.

**CPU:**

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

**CUDA 12.8:**

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Reproducing Results

To regenerate the experimental result tables and figures from the saved predictions:

```bash
bash reproduce.sh
```

The script rebuilds:

- Tables in `report/tables/`
- Figures in `report/figures/`

It does not retrain models and does not require a GPU or the original dataset, provided the saved prediction files are available.

To run the test suite:

```bash
pytest
```

The repository also includes GitHub Actions workflows for automated linting and testing.

## Limitations

- **Dataset scope:** C-MAPSS is a simulated dataset and may not fully represent real industrial operating environments.
- **Temporal dependence:** Consecutive windows from the same engine are correlated, limiting the strict exchangeability assumptions behind conformal coverage guarantees.
- **Calibration data:** The number of available validation engines affects the stability of conformal calibration.
- **Baseline evaluation:** LSTM and Gradient Boosting supplementary results use one seed, limiting conclusions about performance variability.
- **Maintenance assumptions:** The simulated failure and service costs are illustrative and are not validated industrial maintenance costs.
- **Generalisation:** Performance on C-MAPSS does not guarantee equivalent performance on other engine types or industrial datasets.

## Team

**AI Academy · Deep Learning · Cohort II 2026 · Team 6**

| Module | Team Member |
|---|---|
| Data | Nurana Aliyeva |
| Models | Huseynali Mehdiyev |
| Uncertainty | Baylar Bayramov |
| Decision Simulation | Araz Valishov |
| Evaluation, Writing and Repository | Farah Nematzada |

## Final Research Report

**[Read the Final Research Paper (PDF)](report/report.pdf)**

## Acknowledgements

Developed as part of the **AI Academy Deep Learning Program — Cohort II 2026**, under **Track 2: Applied Research**.

**Repository:** [AI Academy | DL Team 6 — Uncertainty-Aware Predictive Maintenance](https://github.com/Nurana100/AI-Academy-DL-Team-6-Uncertainty-Aware-Predictive-Maintenance)

<div align="center">

# Air Pollution Forecasting with Hybrid Prophet + LSTM

**Forecasting daily NO₂ concentration, with an honest test of whether temporal attention helps**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Prophet](https://img.shields.io/badge/Prophet-1.1%2B-1f77b4)
![Data](https://img.shields.io/badge/Data-UCI%20Air%20Quality-green)

<img src="results/figures/10_test_forecast.png" width="90%" alt="Test-set forecasts">

</div>

---

## 📋 Course Information
| Field | Details |
|-------|---------|
| **Course** | CSE465 |
| **Section** | 02 |
| **Instructor** | PDr. Mohammad Ashrafuzzaman Khan [AzK] |

## 👥 Group Members
| Name | Student ID |
|------|-----------|
| Md. Sahinul Islam Rizve | 2232504042 |
| Hasnain Ferdousi Roja | 2231355642 |

---

## Contents
[Overview](#overview) · [Key results](#key-results) · [Dataset](#dataset) · [Method](#method) · [Installation](#installation) · [Usage](#usage) · [Project structure](#project-structure) · [Limitations](#limitations)

## Overview
Air pollution has a slow trend and a weekly rhythm, plus irregular spikes. This project splits the job in two:

1. **Prophet** models the trend and weekly seasonality.
2. An **LSTM** predicts the residual, meaning what Prophet missed.

The final forecast is the sum of the two. A second variant adds multi-head attention to the LSTM to see if it helps.

## Key results
Test set: the last 59 days, forecasting one day ahead. Neural forecasts are the average of 5 random seeds.

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| **Prophet + LSTM** | **19.87** | **15.41** | **11.04%** | **0.470** |
| Prophet + Attention-LSTM | 21.30 | 16.49 | 11.89% | 0.390 |
| Prophet + Ridge autoregression | 22.85 | 18.01 | 12.19% | 0.299 |
| Naive (yesterday) | 24.09 | 18.90 | 13.53% | 0.221 |
| Prophet only | 28.49 | 21.90 | 15.54% | -0.090 |
| Seasonal naive (last week) | 32.13 | 26.01 | 18.88% | -0.387 |

- The hybrid's RMSE is **18% lower than the naive forecast** and 30% lower than Prophet alone.
- **Attention did not help.** The plain LSTM did better on the validation set and on the 5-seed test average (mean single-seed RMSE about 19.9 vs 21.6).
- **The gain is mainly a next-day gain.** From 3 days ahead, the hybrid is only slightly better than Prophet alone.

<img src="results/figures/11_model_comparison.png" width="80%" alt="RMSE by model">

### Forecast horizon
| Days ahead | Hybrid RMSE | Prophet RMSE | Naive RMSE |
|---|---|---|---|
| 1 | 19.87 | 28.49 | 24.09 |
| 3 | 27.30 | 28.49 | 36.20 |
| 7 | 28.20 | 28.49 | 32.13 |
| 14 | 28.40 | 28.49 | 37.81 |

<img src="results/figures/12_horizons.png" width="70%" alt="RMSE by horizon">

## Dataset
[UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality): 9,357 hourly records, March 2004 to April 2005, 13 measured variables. The models use only **NO2(GT)**; the other variables are shown for exploration.

| Column | Meaning |
|---|---|
| `CO(GT)`, `NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)` | Reference analyser readings: carbon monoxide, non-methane hydrocarbons, benzene, nitrogen oxides, nitrogen dioxide |
| `PT08.S1` to `PT08.S5` | Metal-oxide sensor responses |
| `T`, `RH`, `AH` | Temperature, relative humidity, absolute humidity |

![All variables](results/figures/01_all_variables.png)

| Missing values | Correlation |
|---|---|
| ![Missing](results/figures/02_missing_values.png) | ![Correlation](results/figures/04_correlation.png) |

![Distributions](results/figures/03_distributions.png)
![Daily and weekly pattern](results/figures/05_daily_weekly_pattern.png)

## Method
```mermaid
flowchart LR
    A[Hourly data<br/>-200 = missing] --> B[Interpolate and<br/>average per day]
    B --> C[Chronological split<br/>70 / 15 / 15]
    C --> D[Prophet<br/>fit on train]
    D --> E[Residual =<br/>actual - Prophet]
    E --> F[Scale<br/>fit on train]
    F --> G[LSTM]
    D --> H((+))
    G --> H
    H --> I[NO2 forecast]
```

Network architecture (the dashed block exists only in the attention variant):

```mermaid
flowchart LR
    X[Past residuals<br/>lookback x 1] --> L[LSTM<br/>2 layers, dropout 0.2]
    L --> M[Multi-head attention<br/>4 heads]:::opt
    M --> S[Last time step]
    S --> F[Linear] --> Y[Next residual]
    classDef opt stroke-dasharray: 5 5
```

**Split**

![Split](results/figures/06_split.png)

**Training protocol (identical for both networks)**
- Grid search: lookback {14, 30, 60} × hidden size {32, 64, 128}, 3 seeds each, scored by **validation** loss only.
- Adam, learning rate 0.001, batch size 16, at most 100 epochs, early stopping with patience 10.
- The test set is used only for the final report.

| What Prophet learned | What is left for the LSTM |
|---|---|
| ![Prophet](results/figures/07_prophet_components.png) | ![Residuals](results/figures/08_residuals.png) |

![Training curves](results/figures/09_training_curves.png)
![Attention weights](results/figures/13_attention.png)

## Installation
```bash
git clone https://github.com/<your-username>/air-pollution-forecasting.git
cd air-pollution-forecasting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
python main.py            # full experiment, a few minutes on a CPU
python main.py --quick    # fast smoke run, saved to results/quick/
pytest                    # data and leakage checks
```
Metrics are written to `results/metrics/` and figures to `results/figures/`. Exact numbers can differ slightly across library versions and hardware.

**On Kaggle:** import `notebooks/kaggle_notebook.ipynb`, add `data/AirQualityUCI.csv` as an input, and choose *Run All*. After editing `src/`, rebuild it with `python scripts/build_notebook.py` (needs `nbformat`).

## Project structure
```text
.
├── data/              raw dataset and its description
├── src/
│   ├── config.py      all settings
│   ├── data.py        loading, cleaning, windowing
│   ├── models.py      Prophet and the LSTMs
│   ├── train.py       training with early stopping
│   ├── evaluate.py    metrics and linear baseline
│   ├── pipeline.py    the full experiment
│   └── plots.py       all figures
├── notebooks/         Kaggle notebook, with outputs
├── results/           figures and metric tables
├── scripts/           notebook builder
├── tests/             data and leakage checks
├── main.py            entry point
└── requirements.txt
```

## Limitations
- One year of data from one location; the validation and test sets are only 59 days each, and both fall in winter and spring.
- Prophet's trend is extrapolated beyond the training period, so much of the LSTM's work is correcting that drift.
- Missing hours are filled by interpolation, which uses later readings. Excluding the one test day with too few readings changes RMSE only slightly (see `test_metrics_observed_days.csv`).
- Forecasts for days 3, 7 and 14 come from separate direct models and use only past NO₂. Weather forecasts would be a natural next input.

## Authors
Md. Sahinul Islam Rizve and Hasnain Ferdousi Roja. Course project for CSE465 (Pattern Recognition), supervised by Dr. Mohammad Ashrafuzzaman Khan.

## Acknowledgements
S. De Vito et al., *Air Quality* dataset, UCI Machine Learning Repository (CC BY 4.0). Forecasting with [Prophet](https://facebook.github.io/prophet/) and [PyTorch](https://pytorch.org/).

# Mortgage Loan Pricing Optimization

**IDS/Math 586 — Spring 2026**
Preachuk · Lee · Pan · Wu

## Overview

Optimal APR assignment for 15-year fixed-rate conforming mortgages. Estimates a prepayment hazard (logistic + XGBoost), combines it with assumed default and response functions, simulates 180-month cash flows, and solves a MIP for portfolio NPV maximization.

## Repository Structure

```
├── src/                        Source code
│   ├── config.py               Freddie Mac SFLLD column schema
│   ├── load_freddie.py         Parse and filter raw files
│   ├── fetch_rates.py          FRED 15-year rate series
│   ├── build_panel.py          Construct loan-month panel
│   ├── run_pipeline.py         End-to-end data pipeline
│   ├── generate_synthetic.py   Synthetic data for testing
│   ├── sda.py                  Standard Default Assumption curve
│   ├── simulate_cashflows.py   Forward NPV cash flow simulator
│   └── run_logistic.py         Logistic regression estimation
├── data/raw/                   Drop Freddie Mac files here
├── results/
│   ├── logistic/               Logistic regression outputs
│   └── xgboost/                XGBoost outputs
├── figures/                    Report figures
└── docs/                       LaTeX source
```

## Reproduce

```bash
pip install pandas numpy pyarrow statsmodels scikit-learn xgboost matplotlib
# Download Freddie Mac SFLLD sample (2017-2020) + FRED MORTGAGE15US.csv → data/raw/
python -m src.run_pipeline
python -m src.run_logistic
```

## Data

- Freddie Mac SFLLD: https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
- FRED MORTGAGE15US: https://fred.stlouisfed.org/series/MORTGAGE15US

## Key Results

| Model | In-Sample AUC | Out-of-Sample AUC (2019) |
|-------|--------------|--------------------------|
| Logistic | 0.6885 | 0.6927 |
| XGBoost | 0.7522 | 0.7238 |

Rate incentive (orig_rate − market_rate) is the dominant predictor in both models. Each +1 pp of incentive raises monthly prepayment odds by 57.1% (logistic OR = 1.571).

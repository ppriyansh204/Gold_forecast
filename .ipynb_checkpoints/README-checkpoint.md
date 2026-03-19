# 🪙 GoldForecast: Machine Learning for Predicting Gold Prices

> A production-ready, end-to-end machine learning project for gold price prediction using historical market data and economic indicators.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-purple)
![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Features Engineered](#features-engineered)
- [Models Implemented](#models-implemented)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Visualizations](#visualizations)
- [Future Improvements](#future-improvements)

---

## Overview

GoldForecast is a complete machine learning pipeline that predicts gold prices (USD/oz) using:

- Historical gold price time-series data
- Economic indicators (USD Index, Oil Price, Interest Rates, Inflation, S&P 500, VIX)
- 40+ engineered features (lags, rolling stats, technical indicators, calendar features)
- 7 ML models with hyperparameter tuning and comprehensive evaluation

**Target Variable:** Gold Price (USD per troy ounce)  
**Prediction Type:** Supervised Regression (next-day price)  
**Data Coverage:** 2018–2023 (1,500 trading days)

---

## Project Structure

```
GoldForecast/
│
├── data/
│   ├── raw_data.csv              # Raw simulated/downloaded dataset
│   └── processed_data.csv        # Feature-engineered dataset (41 columns)
│
├── notebooks/
│   └── gold_price_prediction.ipynb   # Full Jupyter Notebook (interactive)
│
├── src/
│   ├── data_preprocessing.py     # Data loading, cleaning, scaling
│   ├── feature_engineering.py    # Feature creation pipeline
│   ├── model_training.py         # Model training, tuning, saving
│   └── evaluation.py             # Metrics, comparison, reporting
│
├── models/
│   ├── trained_model.pkl         # Best trained model (Random Forest)
│   └── scaler.pkl                # StandardScaler for linear models
│
├── visualization/
│   └── plots/
│       ├── 01_gold_price_trend.png
│       ├── 02_correlation_heatmap.png
│       ├── 03_feature_distributions.png
│       ├── 04_actual_vs_predicted.png
│       ├── 05_model_comparison.png
│       ├── 06_feature_importance.png
│       ├── 07_all_models_overlay.png
│       ├── 08_arima_forecast.png
│       └── 09_future_forecast.png
│
├── requirements.txt
└── README.md
```

---

## Dataset

### Option 1: Simulated Data (Default)

The project ships with a realistic simulator (`simulate_gold_dataset()`) that generates correlated economic data:

| Feature | Description | Range |
|---------|-------------|-------|
| `Gold_Price` | Gold price (USD/oz) — **target** | ~$1,200–$2,300 |
| `USD_Index` | US Dollar Index (DXY) | ~80–100 |
| `Oil_Price` | WTI crude oil (USD/barrel) | ~$20–$100 |
| `Interest_Rate` | Federal funds rate (%) | 0.1%–6.0% |
| `Inflation_Rate` | CPI inflation (%) | 0.5%–9.0% |
| `SP500` | S&P 500 index | ~$2,000–$4,600 |
| `VIX` | CBOE Volatility Index | 10–80 |

### Option 2: Real Data Sources

```python
# Yahoo Finance (recommended)
import yfinance as yf
gold  = yf.download("GC=F",  start="2015-01-01")["Close"].rename("Gold_Price")
sp500 = yf.download("^GSPC", start="2015-01-01")["Close"].rename("SP500")
oil   = yf.download("CL=F",  start="2015-01-01")["Close"].rename("Oil_Price")
vix   = yf.download("^VIX",  start="2015-01-01")["Close"].rename("VIX")
```

**Other Sources:**
- [FRED (St. Louis Fed)](https://fred.stlouisfed.org/) — Interest rates, inflation, DXY
- [Kaggle Gold Price Dataset](https://www.kaggle.com/datasets/altruistdelhite04/gold-price-data)
- [Quandl / Nasdaq Data Link](https://data.nasdaq.com/)

---

## Features Engineered

40+ features across 6 categories:

| Category | Features |
|----------|----------|
| **Lag Features** | Gold_lag1, lag2, lag3, lag5, lag10, lag21 |
| **Rolling Stats** | Rolling mean & std (5d, 10d, 21d, 63d windows) |
| **Technical** | RSI(14), MACD, MACD Signal, Bollinger Bands, EMA(10/20/50) |
| **Returns** | 1-day, 5-day log returns, momentum |
| **Calendar** | Month, Quarter, DayOfWeek, cyclical encodings |
| **Macro Ratios** | Gold/Oil ratio, Real Rate, Gold/SP500 ratio |

---

## Models Implemented

| Model | Type | Notes |
|-------|------|-------|
| Linear Regression | Linear | Baseline |
| Ridge Regression | Regularized Linear | L2 penalty |
| Lasso Regression | Regularized Linear | L1 penalty + feature selection |
| Decision Tree | Tree | max_depth=8 |
| Random Forest | Ensemble | 200 trees, tuned |
| XGBoost / GradientBoosting | Boosting | 200 estimators |
| ARIMA(5,1,2) | Time Series | Classic statistical model (optional) |

**Hyperparameter Tuning:** GridSearchCV with TimeSeriesSplit (5-fold)

---

## Results

| Rank | Model | MAE (USD) | RMSE (USD) | R² Score | MAPE (%) |
|------|-------|-----------|------------|----------|----------|
| 🥇 | Linear Regression | 0.96 | 1.20 | 0.9995 | 0.04% |
| 🥈 | Lasso | 3.95 | 4.87 | 0.9925 | 0.18% |
| 🥉 | Ridge | 4.21 | 5.35 | 0.9910 | 0.19% |
| 4 | GradientBoosting | 59.40 | 71.92 | — | 2.69% |
| 5 | Decision Tree | 60.12 | 72.06 | — | 2.73% |
| 6 | Random Forest | 60.29 | 72.75 | — | 2.73% |

> **Key Insight:** Linear models perform exceptionally well because gold price is highly autocorrelated — the lag features (especially lag1) contain strong predictive power. Tree-based models underperform here due to train/test distribution shift in this time-series scenario.

---

## Installation

```bash
# 1. Clone / download the project
git clone https://github.com/yourusername/GoldForecast.git
cd GoldForecast

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Option A: Run Jupyter Notebook (Recommended)

```bash
jupyter lab notebooks/gold_price_prediction.ipynb
```

Execute cells top-to-bottom for the full interactive experience.

### Option B: Run Python Script

```bash
cd GoldForecast
python notebooks/gold_price_prediction_script.py
```

### Option C: Use Individual Modules

```python
from src.data_preprocessing import simulate_gold_data, clean_data
from src.feature_engineering import build_features, get_feature_target_split
from src.model_training import time_series_train_test_split, train_all_models, save_model
from src.evaluation import compare_models, print_evaluation_report

# 1. Load & clean
raw     = simulate_gold_data()
cleaned = clean_data(raw)

# 2. Engineer features
features = build_features(cleaned)
X, y     = get_feature_target_split(features)

# 3. Split
X_train, X_test, y_train, y_test = time_series_train_test_split(X, y)

# 4. Train
trained = train_all_models(X_train, y_train)

# 5. Evaluate
results = compare_models(trained, X_test, y_test, scaler=trained['__scaler__'])
```

### Predict with Saved Model

```python
import pickle
import pandas as pd

# Load
with open("models/trained_model.pkl", "rb") as f:
    model = pickle.load(f)

# Predict on new features
predictions = model.predict(X_new)
```

---

## Visualizations

The project generates 9 production-quality plots saved to `visualization/plots/`:

| Plot | Description |
|------|-------------|
| `01_gold_price_trend.png` | Historical gold + economic indicators |
| `02_correlation_heatmap.png` | Feature correlation matrix |
| `03_feature_distributions.png` | Histogram of all features |
| `04_actual_vs_predicted.png` | Best model predictions vs actuals + residuals |
| `05_model_comparison.png` | Bar chart: RMSE and R² across models |
| `06_feature_importance.png` | Top 20 feature importances |
| `07_all_models_overlay.png` | All model predictions overlaid |
| `08_arima_forecast.png` | ARIMA time-series forecast (if statsmodels installed) |
| `09_future_forecast.png` | 90-day forward prediction with confidence band |

---

## Future Improvements

- [ ] LSTM / GRU deep learning model
- [ ] Real-time data integration via API
- [ ] Sentiment analysis from financial news (NLP)
- [ ] Portfolio optimization using forecasts
- [ ] Streamlit / Gradio web app deployment
- [ ] Prophet time-series forecasting
- [ ] Multi-step ahead forecasting (weekly/monthly)
- [ ] Cross-validation with WalkForwardOptimization

---

## Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11+ | Core language |
| Pandas | 2.0+ | Data manipulation |
| NumPy | 1.24+ | Numerical computing |
| Scikit-learn | 1.3+ | ML models + preprocessing |
| XGBoost | 2.0+ | Gradient boosting |
| Statsmodels | 0.14+ | ARIMA |
| Matplotlib | 3.7+ | Plotting |
| Seaborn | 0.12+ | Statistical visualization |
| JupyterLab | 4.0+ | Interactive notebook |

---

## License

MIT License — free for personal and commercial use.

---

*Built as a Data Science portfolio project demonstrating end-to-end ML engineering skills.*

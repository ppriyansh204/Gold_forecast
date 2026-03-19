"""
GoldForecast - Data Preprocessing Module
=========================================
Handles loading, cleaning, and preparing gold price data.
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def simulate_gold_data(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Simulate a realistic gold price dataset with economic indicators.

    Features:
        - Gold Price (USD/oz)
        - USD Index (DXY)
        - Oil Price (WTI, USD/barrel)
        - Interest Rate (%)
        - Inflation Rate (%)
        - S&P 500 Index
        - VIX (Volatility Index)

    Returns:
        pd.DataFrame: Simulated dataset
    """
    np.random.seed(seed)

    dates = pd.date_range(start="2018-01-01", periods=n_samples, freq="B")  # Business days

    # --- Base Trends ---
    t = np.arange(n_samples)

    # Gold: Upward trend + cycles + noise
    gold_trend = 1200 + 0.5 * t
    gold_cycle = 80 * np.sin(2 * np.pi * t / 252)         # Annual cycle
    gold_noise = np.random.normal(0, 15, n_samples)
    gold_shock = np.where(t > 500, 300, 0)                 # COVID/post-COVID shock
    gold_price = gold_trend + gold_cycle + gold_noise + gold_shock
    gold_price = np.maximum(gold_price, 900)               # Floor at $900

    # USD Index: Negatively correlated with gold
    usd_base = 97 - 0.01 * t + 2 * np.sin(2 * np.pi * t / 200)
    usd_noise = np.random.normal(0, 0.5, n_samples)
    usd_index = usd_base + usd_noise

    # Oil Price: Somewhat correlated with gold
    oil_base = 60 + 0.02 * t + 10 * np.sin(2 * np.pi * t / 300)
    oil_noise = np.random.normal(0, 2, n_samples)
    oil_crash = np.where((t > 550) & (t < 620), -30, 0)   # Oil crash
    oil_price = oil_base + oil_noise + oil_crash
    oil_price = np.maximum(oil_price, 10)

    # Interest Rate
    interest_rate = 2.5 - 0.003 * t + 0.5 * np.sin(2 * np.pi * t / 400)
    interest_rate = np.clip(interest_rate + np.random.normal(0, 0.1, n_samples), 0.1, 6.0)

    # Inflation Rate
    inflation_rate = 2.0 + 0.002 * t + 1.5 * np.sin(2 * np.pi * t / 500)
    inflation_rate = np.clip(inflation_rate + np.random.normal(0, 0.2, n_samples), 0.5, 9.0)

    # S&P 500
    sp500_trend = 2800 + 1.2 * t + 200 * np.sin(2 * np.pi * t / 252)
    sp500_noise = np.random.normal(0, 30, n_samples)
    sp500_crash = np.where((t > 540) & (t < 600), -700, 0)
    sp500 = sp500_trend + sp500_noise + sp500_crash
    sp500 = np.maximum(sp500, 2000)

    # VIX (Fear index — spikes during crises)
    vix_base = 15 + 5 * np.abs(np.sin(2 * np.pi * t / 252))
    vix_spike = np.where((t > 540) & (t < 600), 50, 0)
    vix = vix_base + vix_spike + np.random.normal(0, 2, n_samples)
    vix = np.maximum(vix, 10)

    df = pd.DataFrame({
        "Date": dates,
        "Gold_Price": np.round(gold_price, 2),
        "USD_Index": np.round(usd_index, 2),
        "Oil_Price": np.round(oil_price, 2),
        "Interest_Rate": np.round(interest_rate, 2),
        "Inflation_Rate": np.round(inflation_rate, 2),
        "SP500": np.round(sp500, 2),
        "VIX": np.round(vix, 2),
    })

    df.set_index("Date", inplace=True)
    return df


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV data."""
    df = pd.read_csv(filepath, parse_dates=["Date"], index_col="Date")
    print(f"[INFO] Loaded {len(df)} rows from {filepath}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset:
    - Drop duplicates
    - Handle missing values
    - Remove outliers using IQR
    - Sort by date
    """
    print(f"[INFO] Starting cleaning. Shape: {df.shape}")

    # Drop duplicates
    df = df[~df.index.duplicated(keep="first")]

    # Sort chronologically
    df.sort_index(inplace=True)

    # Handle missing values — forward fill then backward fill
    missing_before = df.isnull().sum().sum()
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    print(f"[INFO] Filled {missing_before} missing values.")

    # Remove outliers (IQR method) only for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.01)
        Q3 = df[col].quantile(0.99)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if outliers > 0:
            df[col] = df[col].clip(lower, upper)
            print(f"[INFO] Clipped {outliers} outliers in '{col}'")

    print(f"[INFO] Cleaning complete. Shape: {df.shape}")
    return df


def scale_features(df: pd.DataFrame, target_col: str = "Gold_Price", method: str = "minmax"):
    """
    Scale features. Returns scaled dataframe, scaler for features, and scaler for target.

    Args:
        df: Input DataFrame
        target_col: Target column name
        method: 'minmax' or 'standard'

    Returns:
        df_scaled, feature_scaler, target_scaler
    """
    ScalerClass = MinMaxScaler if method == "minmax" else StandardScaler

    feature_cols = [c for c in df.columns if c != target_col]

    feature_scaler = ScalerClass()
    target_scaler = ScalerClass()

    df_scaled = df.copy()
    df_scaled[feature_cols] = feature_scaler.fit_transform(df[feature_cols])
    df_scaled[[target_col]] = target_scaler.fit_transform(df[[target_col]])

    return df_scaled, feature_scaler, target_scaler


def save_data(df: pd.DataFrame, filepath: str) -> None:
    """Save DataFrame to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath)
    print(f"[INFO] Saved data to {filepath}")


def get_data_summary(df: pd.DataFrame) -> dict:
    """Return a summary dictionary of the dataset."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "date_range": (str(df.index.min()), str(df.index.max())),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "describe": df.describe().to_dict(),
    }


if __name__ == "__main__":
    # --- Demo Run ---
    print("=" * 60)
    print("GoldForecast — Data Preprocessing")
    print("=" * 60)

    # 1. Simulate data
    raw_df = simulate_gold_data()
    save_data(raw_df, "data/raw_data.csv")

    # 2. Clean
    clean_df = clean_data(raw_df)
    save_data(clean_df, "data/processed_data.csv")

    # 3. Summary
    summary = get_data_summary(clean_df)
    print(f"\nDataset shape : {summary['shape']}")
    print(f"Date range    : {summary['date_range'][0]} → {summary['date_range'][1]}")
    print(f"Columns       : {summary['columns']}")
    print("\nFirst 5 rows:")
    print(clean_df.head())

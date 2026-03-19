"""
GoldForecast - Feature Engineering Module
==========================================
Creates lag features, rolling statistics, technical indicators,
and time-based features to enrich the dataset for ML models.
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
#  Lag Features
# ─────────────────────────────────────────────

def add_lag_features(df: pd.DataFrame, col: str, lags: list[int]) -> pd.DataFrame:
    """
    Add lagged versions of a column.

    Example: lags=[1, 5, 10] creates Gold_Price_lag1, ..._lag5, ..._lag10
    """
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


# ─────────────────────────────────────────────
#  Rolling Statistics
# ─────────────────────────────────────────────

def add_rolling_features(df: pd.DataFrame, col: str, windows: list[int]) -> pd.DataFrame:
    """
    Add rolling mean and standard deviation for given windows.
    """
    for w in windows:
        df[f"{col}_rollmean{w}"] = df[col].rolling(window=w).mean()
        df[f"{col}_rollstd{w}"]  = df[col].rolling(window=w).std()
    return df


# ─────────────────────────────────────────────
#  Technical Indicators
# ─────────────────────────────────────────────

def add_rsi(df: pd.DataFrame, col: str = "Gold_Price", period: int = 14) -> pd.DataFrame:
    """Relative Strength Index (RSI)."""
    delta = df[col].diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs  = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    df["RSI"] = np.round(rsi, 2)
    return df


def add_macd(df: pd.DataFrame, col: str = "Gold_Price",
             fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Moving Average Convergence Divergence (MACD)."""
    ema_fast   = df[col].ewm(span=fast, adjust=False).mean()
    ema_slow   = df[col].ewm(span=slow, adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    df["MACD"]        = np.round(macd_line, 4)
    df["MACD_Signal"] = np.round(signal_line, 4)
    df["MACD_Hist"]   = np.round(macd_line - signal_line, 4)
    return df


def add_bollinger_bands(df: pd.DataFrame, col: str = "Gold_Price",
                        window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands."""
    rolling_mean = df[col].rolling(window=window).mean()
    rolling_std  = df[col].rolling(window=window).std()
    df["BB_Upper"] = np.round(rolling_mean + num_std * rolling_std, 2)
    df["BB_Lower"] = np.round(rolling_mean - num_std * rolling_std, 2)
    df["BB_Width"] = np.round(df["BB_Upper"] - df["BB_Lower"], 2)
    df["BB_Pos"]   = np.round(
        (df[col] - df["BB_Lower"]) / (df["BB_Width"] + 1e-10), 4
    )
    return df


def add_ema(df: pd.DataFrame, col: str = "Gold_Price",
            spans: list[int] = [10, 20, 50]) -> pd.DataFrame:
    """Exponential Moving Averages."""
    for span in spans:
        df[f"EMA_{span}"] = df[col].ewm(span=span, adjust=False).mean().round(2)
    return df


# ─────────────────────────────────────────────
#  Return / Momentum Features
# ─────────────────────────────────────────────

def add_return_features(df: pd.DataFrame, col: str = "Gold_Price") -> pd.DataFrame:
    """Daily, weekly, monthly returns and momentum."""
    df[f"{col}_ret1d"]  = df[col].pct_change(1).round(6)
    df[f"{col}_ret5d"]  = df[col].pct_change(5).round(6)
    df[f"{col}_ret21d"] = df[col].pct_change(21).round(6)
    # Log returns
    df[f"{col}_logret"] = np.log(df[col] / df[col].shift(1)).round(6)
    return df


# ─────────────────────────────────────────────
#  Time-Based Features
# ─────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar-based features from the DateTimeIndex."""
    df["Year"]        = df.index.year
    df["Month"]       = df.index.month
    df["Quarter"]     = df.index.quarter
    df["DayOfWeek"]   = df.index.dayofweek       # 0=Mon … 4=Fri
    df["DayOfYear"]   = df.index.dayofyear
    df["WeekOfYear"]  = df.index.isocalendar().week.astype(int)

    # Cyclical encoding for periodicity
    df["Month_sin"]   = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"]   = np.cos(2 * np.pi * df["Month"] / 12)
    df["DOW_sin"]     = np.sin(2 * np.pi * df["DayOfWeek"] / 5)
    df["DOW_cos"]     = np.cos(2 * np.pi * df["DayOfWeek"] / 5)

    return df


# ─────────────────────────────────────────────
#  Cross-Asset Ratio Features
# ─────────────────────────────────────────────

def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios between assets (classic macro indicators)."""
    if "Gold_Price" in df.columns and "Oil_Price" in df.columns:
        df["Gold_Oil_Ratio"] = (df["Gold_Price"] / (df["Oil_Price"] + 1e-10)).round(4)
    if "Gold_Price" in df.columns and "SP500" in df.columns:
        df["Gold_SP500_Ratio"] = (df["Gold_Price"] / (df["SP500"] + 1e-10)).round(6)
    if "Gold_Price" in df.columns and "USD_Index" in df.columns:
        df["Gold_USD_Ratio"] = (df["Gold_Price"] / (df["USD_Index"] + 1e-10)).round(4)
    if "Interest_Rate" in df.columns and "Inflation_Rate" in df.columns:
        df["Real_Rate"] = (df["Interest_Rate"] - df["Inflation_Rate"]).round(4)
    return df


# ─────────────────────────────────────────────
#  Pipeline Entrypoint
# ─────────────────────────────────────────────

def build_features(df: pd.DataFrame, target_col: str = "Gold_Price") -> pd.DataFrame:
    """
    Run the full feature engineering pipeline.

    Args:
        df:         Cleaned DataFrame (from data_preprocessing.py)
        target_col: Name of the prediction target column

    Returns:
        Feature-enriched DataFrame with NaN rows dropped.
    """
    df = df.copy()
    print(f"[FE] Starting feature engineering. Input shape: {df.shape}")

    # Lag features
    df = add_lag_features(df, target_col, lags=[1, 2, 3, 5, 10, 21])

    # Rolling features
    df = add_rolling_features(df, target_col, windows=[5, 10, 21, 63])

    # Technical indicators
    df = add_rsi(df, col=target_col, period=14)
    df = add_macd(df, col=target_col)
    df = add_bollinger_bands(df, col=target_col, window=20)
    df = add_ema(df, col=target_col, spans=[10, 20, 50])

    # Returns / momentum
    df = add_return_features(df, col=target_col)

    # Time features
    df = add_time_features(df)

    # Ratio / macro features
    df = add_ratio_features(df)

    # Drop NaN rows introduced by lags/rolling
    before = len(df)
    df.dropna(inplace=True)
    after  = len(df)
    print(f"[FE] Dropped {before - after} NaN rows. Output shape: {df.shape}")

    return df


def get_feature_target_split(df: pd.DataFrame,
                              target_col: str = "Gold_Price"):
    """Return X (features) and y (target)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_preprocessing import simulate_gold_data, clean_data

    print("=" * 60)
    print("GoldForecast — Feature Engineering")
    print("=" * 60)

    raw = simulate_gold_data()
    cleaned = clean_data(raw)
    features = build_features(cleaned)

    X, y = get_feature_target_split(features)
    print(f"\nFeature matrix X : {X.shape}")
    print(f"Target vector y  : {y.shape}")
    print(f"\nSample features:\n{list(X.columns)}")

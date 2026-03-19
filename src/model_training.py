"""
GoldForecast - Model Training Module
======================================
Trains multiple regression models:
  - Linear Regression
  - Ridge Regression
  - Lasso Regression
  - Decision Tree Regressor
  - Random Forest Regressor
  - XGBoost Regressor (if available)
  - Gradient Boosting (fallback for XGBoost)

Also includes hyperparameter tuning with GridSearchCV and
model persistence (save / load with pickle).
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# Optional XGBoost
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] XGBoost not installed. Falling back to GradientBoostingRegressor.")

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  Train / Test Split (Time-Series Aware)
# ─────────────────────────────────────────────

def time_series_train_test_split(X: pd.DataFrame, y: pd.Series,
                                  test_size: float = 0.2):
    """
    Chronological split — no shuffling for time-series data.

    Returns:
        X_train, X_test, y_train, y_test
    """
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    print(f"[SPLIT] Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
#  Model Definitions
# ─────────────────────────────────────────────

def get_base_models() -> dict:
    """
    Return a dictionary of baseline models with default parameters.
    """
    models = {
        "Linear_Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1, max_iter=5000),
        "Decision_Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random_Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10,
            n_jobs=-1, random_state=42
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=6, subsample=0.8,
            colsample_bytree=0.8, random_state=42,
            verbosity=0
        )
    else:
        models["GradientBoosting"] = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=5, random_state=42
        )

    return models


# ─────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────

def train_all_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """
    Train all baseline models on the training set.

    Returns:
        dict of {model_name: fitted_model}
    """
    models    = get_base_models()
    trained   = {}
    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X_train)

    for name, model in models.items():
        print(f"  ➤  Training {name}...", end="")
        if name in ("Linear_Regression", "Ridge", "Lasso"):
            model.fit(X_scaled, y_train)
        else:
            model.fit(X_train, y_train)
        trained[name] = model
        print(" ✔")

    # Save the scaler alongside models
    trained["__scaler__"] = scaler
    return trained


# ─────────────────────────────────────────────
#  Hyperparameter Tuning
# ─────────────────────────────────────────────

PARAM_GRIDS = {
    "Random_Forest": {
        "n_estimators":  [100, 200],
        "max_depth":     [8, 10, 15],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", "log2"],
    },
    "Decision_Tree": {
        "max_depth":          [5, 8, 12],
        "min_samples_split":  [2, 5, 10],
        "min_samples_leaf":   [1, 2, 4],
    },
    "Ridge": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "Lasso": {
        "alpha": [0.001, 0.01, 0.1, 1.0],
    },
}


def tune_model(model_name: str,
               X_train: pd.DataFrame,
               y_train: pd.Series,
               cv_splits: int = 5,
               scoring: str = "neg_mean_squared_error") -> object:
    """
    Run GridSearchCV on the specified model.

    Args:
        model_name: Key from PARAM_GRIDS
        X_train, y_train: Training data
        cv_splits: Number of TimeSeriesSplit folds
        scoring: sklearn scoring metric

    Returns:
        Best estimator from GridSearchCV
    """
    if model_name not in PARAM_GRIDS:
        raise ValueError(f"No param grid defined for '{model_name}'. "
                         f"Available: {list(PARAM_GRIDS.keys())}")

    models    = get_base_models()
    base_model = models[model_name]
    param_grid = PARAM_GRIDS[model_name]
    tscv       = TimeSeriesSplit(n_splits=cv_splits)

    print(f"\n[TUNE] GridSearchCV for {model_name} ({cv_splits}-fold TimeSeriesSplit)...")
    gs = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=tscv,
        scoring=scoring,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )

    scaler   = StandardScaler()
    needs_scale = model_name in ("Ridge", "Lasso", "Linear_Regression")
    X_fit   = scaler.fit_transform(X_train) if needs_scale else X_train

    gs.fit(X_fit, y_train)
    print(f"  Best params : {gs.best_params_}")
    print(f"  Best CV score (neg MSE): {gs.best_score_:.4f}")

    best_model = gs.best_estimator_
    return best_model


# ─────────────────────────────────────────────
#  Prediction
# ─────────────────────────────────────────────

def predict(model, X_test: pd.DataFrame, scaler=None,
            model_name: str = "") -> np.ndarray:
    """
    Make predictions, applying scaler for linear models.
    """
    linear_models = ("Linear_Regression", "Ridge", "Lasso")
    if scaler is not None and model_name in linear_models:
        X_test_scaled = scaler.transform(X_test)
        return model.predict(X_test_scaled)
    return model.predict(X_test)


# ─────────────────────────────────────────────
#  Model Persistence
# ─────────────────────────────────────────────

def save_model(model, filename: str) -> str:
    """Save model to models/ directory using pickle."""
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[SAVE] Model saved → {path}")
    return path


def load_model(filename: str):
    """Load model from models/ directory."""
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"[LOAD] Model loaded ← {path}")
    return model


def save_all_models(trained_models: dict) -> None:
    """Save all trained models to disk."""
    for name, model in trained_models.items():
        if name.startswith("__"):   # skip internal keys like __scaler__
            safe_name = "scaler.pkl"
        else:
            safe_name = f"{name}.pkl"
        save_model(model, safe_name)


# ─────────────────────────────────────────────
#  Feature Importance
# ─────────────────────────────────────────────

def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """
    Extract feature importances from tree-based models.
    Falls back to coefficient magnitudes for linear models.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        return pd.DataFrame()

    fi = pd.DataFrame({
        "Feature":    feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    return fi


# ─────────────────────────────────────────────
#  Quick Demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_preprocessing import simulate_gold_data, clean_data
    from src.feature_engineering import build_features, get_feature_target_split

    print("=" * 60)
    print("GoldForecast — Model Training")
    print("=" * 60)

    raw      = simulate_gold_data()
    cleaned  = clean_data(raw)
    features = build_features(cleaned)
    X, y     = get_feature_target_split(features)

    X_train, X_test, y_train, y_test = time_series_train_test_split(X, y)

    print("\n[TRAIN] Training all baseline models...")
    trained = train_all_models(X_train, y_train)

    print("\n[TUNE] Tuning Random Forest...")
    best_rf = tune_model("Random_Forest", X_train, y_train)

    save_model(best_rf, "trained_model.pkl")
    print("\nDone. Best Random Forest saved.")

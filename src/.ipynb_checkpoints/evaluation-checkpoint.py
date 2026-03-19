"""
GoldForecast - Model Evaluation Module
========================================
Computes regression metrics (MAE, MSE, RMSE, R², MAPE)
and generates a comparison report for all trained models.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ─────────────────────────────────────────────
#  Core Metrics
# ─────────────────────────────────────────────

def mean_absolute_percentage_error(y_true: np.ndarray,
                                   y_pred: np.ndarray) -> float:
    """MAPE — guards against zero division."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask   = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_model(y_true, y_pred, model_name: str = "Model") -> dict:
    """
    Compute all regression evaluation metrics.

    Returns:
        dict with keys: Model, MAE, MSE, RMSE, R2, MAPE
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)

    return {
        "Model": model_name,
        "MAE":   round(mae,  4),
        "MSE":   round(mse,  4),
        "RMSE":  round(rmse, 4),
        "R2":    round(r2,   4),
        "MAPE":  round(mape, 4),
    }


# ─────────────────────────────────────────────
#  Multi-Model Comparison
# ─────────────────────────────────────────────

def compare_models(trained_models: dict,
                   X_test: pd.DataFrame,
                   y_test: pd.Series,
                   scaler=None) -> pd.DataFrame:
    """
    Evaluate all models on the test set and return a comparison DataFrame.

    Args:
        trained_models: dict returned by train_all_models()
        X_test, y_test: test data
        scaler:         StandardScaler from training (for linear models)

    Returns:
        pd.DataFrame sorted by RMSE ascending
    """
    from src.model_training import predict   # avoid circular import at module level

    results = []
    linear_models = ("Linear_Regression", "Ridge", "Lasso")

    for name, model in trained_models.items():
        if name.startswith("__"):
            continue  # skip __scaler__
        y_pred = predict(model, X_test, scaler=scaler, model_name=name)
        metrics = evaluate_model(y_test, y_pred, model_name=name)
        results.append(metrics)
        _print_metrics(metrics)

    df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    df.index += 1  # 1-based ranking
    return df


def _print_metrics(m: dict) -> None:
    print(
        f"  [{m['Model']:25s}]  "
        f"MAE={m['MAE']:8.3f}  "
        f"RMSE={m['RMSE']:8.3f}  "
        f"R²={m['R2']:6.4f}  "
        f"MAPE={m['MAPE']:5.2f}%"
    )


# ─────────────────────────────────────────────
#  Best Model Selector
# ─────────────────────────────────────────────

def get_best_model(comparison_df: pd.DataFrame,
                   metric: str = "RMSE") -> str:
    """Return the name of the best model by a given metric."""
    ascending = metric not in ("R2",)  # R2 is better when higher
    row = comparison_df.sort_values(metric, ascending=ascending).iloc[0]
    best = row["Model"]
    print(f"\n[EVAL] Best model by {metric}: {best}  ({metric}={row[metric]})")
    return best


# ─────────────────────────────────────────────
#  Residual Analysis
# ─────────────────────────────────────────────

def residual_analysis(y_true, y_pred) -> dict:
    """
    Compute residuals and summary statistics.

    Returns:
        dict with residuals array and statistics
    """
    y_true    = np.array(y_true)
    y_pred    = np.array(y_pred)
    residuals = y_true - y_pred

    return {
        "residuals":  residuals,
        "mean":       round(float(np.mean(residuals)), 4),
        "std":        round(float(np.std(residuals)),  4),
        "min":        round(float(np.min(residuals)),  4),
        "max":        round(float(np.max(residuals)),  4),
        "skewness":   round(float(pd.Series(residuals).skew()), 4),
        "kurtosis":   round(float(pd.Series(residuals).kurt()), 4),
    }


# ─────────────────────────────────────────────
#  Direction Accuracy
# ─────────────────────────────────────────────

def directional_accuracy(y_true, y_pred) -> float:
    """
    Percentage of time the model predicts the correct direction
    (up vs down) compared to the actual movement.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    actual_direction    = np.sign(np.diff(y_true))
    predicted_direction = np.sign(np.diff(y_pred))
    accuracy = np.mean(actual_direction == predicted_direction) * 100
    return round(float(accuracy), 2)


# ─────────────────────────────────────────────
#  Report Generator
# ─────────────────────────────────────────────

def print_evaluation_report(comparison_df: pd.DataFrame,
                             best_model_name: str,
                             y_true, y_pred_best) -> None:
    """Print a formatted evaluation report to console."""
    sep = "=" * 70

    print(f"\n{sep}")
    print("  GOLDFORECAST — MODEL EVALUATION REPORT")
    print(sep)
    print("\n📊  All Models — Test Set Performance:\n")
    print(comparison_df.to_string(index=True))

    print(f"\n{sep}")
    print(f"  🏆  Best Model: {best_model_name}")
    print(sep)

    res = residual_analysis(y_true, y_pred_best)
    print(f"\n  Residuals:")
    print(f"    Mean     : {res['mean']}")
    print(f"    Std Dev  : {res['std']}")
    print(f"    Skewness : {res['skewness']}")
    print(f"    Kurtosis : {res['kurtosis']}")

    da = directional_accuracy(y_true, y_pred_best)
    print(f"\n  Directional Accuracy: {da}%")
    print(sep)


# ─────────────────────────────────────────────
#  Quick Demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_preprocessing import simulate_gold_data, clean_data
    from src.feature_engineering import build_features, get_feature_target_split
    from src.model_training import (
        time_series_train_test_split,
        train_all_models,
        predict,
    )

    print("=" * 60)
    print("GoldForecast — Model Evaluation")
    print("=" * 60)

    raw      = simulate_gold_data()
    cleaned  = clean_data(raw)
    features = build_features(cleaned)
    X, y     = get_feature_target_split(features)

    X_train, X_test, y_train, y_test = time_series_train_test_split(X, y)

    print("\nTraining models...")
    trained = train_all_models(X_train, y_train)
    scaler  = trained.get("__scaler__")

    print("\nEvaluating models on test set:")
    comp_df = compare_models(trained, X_test, y_test, scaler=scaler)

    best_name = get_best_model(comp_df)
    best_model = trained[best_name]
    y_pred_best = predict(best_model, X_test, scaler=scaler, model_name=best_name)

    print_evaluation_report(comp_df, best_name, y_test.values, y_pred_best)

from __future__ import annotations

import math

import numpy as np

try:
    import joblib
    import mlflow
    import mlflow.sklearn
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
except ImportError:
    from common import joblib
    from fallback_models import LinearRegression, RandomForestRegressor

    mlflow = None

    def train_test_split(x, y, test_size, random_state):
        rng = np.random.default_rng(random_state)
        indices = np.arange(len(x))
        rng.shuffle(indices)
        test_count = int(math.ceil(len(indices) * test_size))
        test_indices = indices[:test_count]
        train_indices = indices[test_count:]
        return x.iloc[train_indices], x.iloc[test_indices], y.iloc[train_indices], y.iloc[test_indices]

    def mean_absolute_error(y_true, y_pred):
        return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

    def mean_squared_error(y_true, y_pred):
        errors = np.asarray(y_true) - np.asarray(y_pred)
        return float(np.mean(errors * errors))

    def r2_score(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        total = np.sum((y_true - np.mean(y_true)) ** 2)
        residual = np.sum((y_true - y_pred) ** 2)
        return float(1 - residual / total) if total else 0.0

from common import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    ensure_directories,
    joblib,
    load_training_data,
    save_champion,
    save_json,
    split_features_target,
)


EXPERIMENT_NAME = "fleettrack-fuel-cost"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def calculate_metrics(model, x_test, y_test) -> dict[str, float]:
    predictions = model.predict(x_test)
    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(math.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }


def serializable_params(model) -> dict[str, str | int | float | bool | None]:
    return {key: value for key, value in model.get_params().items()}


def train_and_log_model(name: str, model, x_train, x_test, y_train, y_test) -> dict[str, float | str]:
    if mlflow is None:
        model.fit(x_train, y_train)
        metrics = calculate_metrics(model, x_test, y_test)
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        save_json(PROJECT_ROOT / "mlruns" / f"{name}_fallback_run.json", {
            "run_name": name,
            "tag": {"priority": "high"},
            "params": serializable_params(model),
            "metrics": metrics,
        })
        return {"name": name, **metrics}

    with mlflow.start_run(run_name=name):
        mlflow.set_tag("priority", "high")
        mlflow.log_params(serializable_params(model))
        model.fit(x_train, y_train)
        metrics = calculate_metrics(model, x_test, y_test)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

    return {"name": name, **metrics}


def main() -> None:
    ensure_directories()
    if mlflow is not None:
        mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())
        mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_training_data()
    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    candidates = [
        ("LinearRegression", LinearRegression()),
        ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)),
    ]

    results = [
        train_and_log_model(name, model, x_train, x_test, y_train, y_test)
        for name, model in candidates
    ]
    best = min(results, key=lambda item: item["rmse"])

    best_model = joblib.load(MODELS_DIR / f"{best['name']}.joblib")
    metadata = {
        "model_name": best["name"],
        "feature_columns": FEATURE_COLUMNS,
        "target_column": "fuel_cost",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "selection_metric": "rmse",
        "selection_metric_value": best["rmse"],
    }
    save_champion(best_model, metadata)

    output = {
        "experiment_name": EXPERIMENT_NAME,
        "models": results,
        "best_model": best["name"],
        "best_metric_name": "rmse",
        "best_metric_value": best["rmse"],
    }
    save_json(RESULTS_DIR / "step1_s1.json", output)
    print(output)


if __name__ == "__main__":
    main()

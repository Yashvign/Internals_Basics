from __future__ import annotations

import pandas as pd

from common import (
    RESULTS_DIR,
    load_champion_metadata,
    load_champion_model,
    load_new_data,
    load_training_data,
    save_champion,
    save_json,
    split_features_target,
)
from train import LinearRegression, RANDOM_STATE, TEST_SIZE, RandomForestRegressor, mean_absolute_error, train_test_split


MIN_IMPROVEMENT_THRESHOLD = 0.5


def build_model(model_name: str):
    if model_name == "LinearRegression":
        return LinearRegression()
    if model_name == "RandomForest":
        return RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    raise ValueError(f"Unsupported champion model type: {model_name}")


def main() -> None:
    original_df = load_training_data()
    new_df = load_new_data()
    combined_df = pd.concat([original_df, new_df], ignore_index=True)

    x, y = split_features_target(combined_df)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    metadata = load_champion_metadata()
    champion_model = load_champion_model()
    champion_predictions = champion_model.predict(x_test)
    champion_mae = float(mean_absolute_error(y_test, champion_predictions))

    retrained_model = build_model(metadata["model_name"])
    retrained_model.fit(x_train, y_train)
    retrained_predictions = retrained_model.predict(x_test)
    retrained_mae = float(mean_absolute_error(y_test, retrained_predictions))

    improvement = champion_mae - retrained_mae
    if improvement >= MIN_IMPROVEMENT_THRESHOLD:
        action = "promoted"
        updated_metadata = {
            **metadata,
            "trained_on_rows": int(len(combined_df)),
            "promotion_metric": "mae",
            "promotion_improvement": improvement,
        }
        save_champion(retrained_model, updated_metadata)
    else:
        action = "kept_champion"

    output = {
        "original_data_rows": int(len(original_df)),
        "new_data_rows": int(len(new_df)),
        "combined_data_rows": int(len(combined_df)),
        "champion_mae": champion_mae,
        "retrained_mae": retrained_mae,
        "improvement": improvement,
        "min_improvement_threshold": MIN_IMPROVEMENT_THRESHOLD,
        "action": action,
        "comparison_metric": "mae",
    }
    save_json(RESULTS_DIR / "step4_s8.json", output)
    print(output)


if __name__ == "__main__":
    main()

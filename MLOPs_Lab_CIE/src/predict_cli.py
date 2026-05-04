from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import FEATURE_COLUMNS, PROJECT_ROOT, RESULTS_DIR, load_champion_model, save_json


TEST_INPUT = {
    "trip_distance_km": 332.4,
    "vehicle_age_years": 9,
    "load_weight_tons": 3.7,
    "route_type": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict FleetTrack trip fuel cost.")
    parser.add_argument("--trip_distance_km", type=float, required=True)
    parser.add_argument("--vehicle_age_years", type=int, required=True)
    parser.add_argument("--load_weight_tons", type=float, required=True)
    parser.add_argument("--route_type", type=int, required=True)
    parser.add_argument("--result-path", type=str, default=None)
    return parser.parse_args()


def predict(features: dict[str, float | int]) -> float:
    model = load_champion_model()
    frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    return float(model.predict(frame)[0])


def main() -> None:
    args = parse_args()
    features = {
        "trip_distance_km": args.trip_distance_km,
        "vehicle_age_years": args.vehicle_age_years,
        "load_weight_tons": args.load_weight_tons,
        "route_type": args.route_type,
    }
    prediction = predict(features)
    payload = {
        "image_name": "fleettrack-predictor",
        "image_tag": "v1",
        "base_image": "python:3.10-slim",
        "test_input": features,
        "prediction": prediction,
    }

    if args.result_path:
        result_path = Path(args.result_path)
        if not result_path.is_absolute():
            result_path = RESULTS_DIR / result_path if result_path.parent == Path(".") else PROJECT_ROOT / result_path
        save_json(result_path, payload)

    print(payload)


if __name__ == "__main__":
    main()

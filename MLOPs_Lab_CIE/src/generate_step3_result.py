from __future__ import annotations

from api import TripFeatures, estimate, ping
from common import RESULTS_DIR, save_json


TEST_INPUT = {
    "trip_distance_km": 332.4,
    "vehicle_age_years": 9,
    "load_weight_tons": 3.7,
    "route_type": 2,
}


def main() -> None:
    response = estimate(TripFeatures(**TEST_INPUT))
    output = {
        "health_endpoint": "/ping",
        "predict_endpoint": "/estimate",
        "port": 9000,
        "health_response": ping(),
        "test_input": TEST_INPUT,
        "prediction": response["prediction"],
    }
    save_json(RESULTS_DIR / "step3_s4.json", output)
    print(output)


if __name__ == "__main__":
    main()


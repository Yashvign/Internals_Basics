from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import joblib
except ImportError:
    class _PickleJoblib:
        @staticmethod
        def dump(obj: Any, path: Path) -> None:
            with Path(path).open("wb") as file:
                pickle.dump(obj, file)

        @staticmethod
        def load(path: Path) -> Any:
            with Path(path).open("rb") as file:
                return pickle.load(file)

    joblib = _PickleJoblib()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

FEATURE_COLUMNS = [
    "trip_distance_km",
    "vehicle_age_years",
    "load_weight_tons",
    "route_type",
]
TARGET_COLUMN = "fuel_cost"
MODEL_PATH = MODELS_DIR / "champion_model.joblib"
METADATA_PATH = MODELS_DIR / "champion_metadata.json"


def ensure_directories() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_training_data() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "training_data.csv")


def load_new_data() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "new_data.csv")


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4)


def load_champion_model() -> Any:
    return joblib.load(MODEL_PATH)


def load_champion_metadata() -> dict[str, Any]:
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_champion(model: Any, metadata: dict[str, Any]) -> None:
    ensure_directories()
    joblib.dump(model, MODEL_PATH)
    save_json(METADATA_PATH, metadata)

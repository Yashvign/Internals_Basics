from __future__ import annotations

import pandas as pd

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError:
    class FastAPI:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, *_args, **_kwargs):
            return lambda function: function

        def post(self, *_args, **_kwargs):
            return lambda function: function

    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: str):
            self.status_code = status_code
            self.detail = detail
            super().__init__(detail)

    def Field(default, **_kwargs):
        return default

    class BaseModel:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def model_dump(self):
            return dict(self.__dict__)

from common import FEATURE_COLUMNS, MODEL_PATH, load_champion_model


app = FastAPI(title="FleetTrack Fuel Cost API")

try:
    MODEL = load_champion_model()
except FileNotFoundError:
    MODEL = None


class TripFeatures(BaseModel):
    trip_distance_km: float = Field(..., ge=10, le=500)
    vehicle_age_years: int = Field(..., ge=1, le=15)
    load_weight_tons: float = Field(..., ge=0.5, le=10)
    route_type: int = Field(..., ge=1, le=3)


@app.get("/ping")
def ping() -> dict[str, bool | str]:
    return {"status": "healthy", "model_loaded": MODEL is not None}


@app.post("/estimate")
def estimate(features: TripFeatures) -> dict[str, float]:
    if MODEL is None:
        raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")

    payload = features.model_dump()
    frame = pd.DataFrame([payload], columns=FEATURE_COLUMNS)
    prediction = float(MODEL.predict(frame)[0])
    return {"prediction": prediction}

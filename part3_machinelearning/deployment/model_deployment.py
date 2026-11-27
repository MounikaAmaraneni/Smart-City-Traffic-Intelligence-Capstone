
from pathlib import Path
from datetime import datetime
import math
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
PART3_DIR = BASE_DIR.parent
MODEL_DIR = PART3_DIR / "models"

model = joblib.load(MODEL_DIR / "traffic_rf_model.joblib")

feature_columns = joblib.load(
    MODEL_DIR / "traffic_rf_features.joblib"
)

app = FastAPI(
    title="Smart City Traffic Prediction API",
    version="1.0"
)


class TrafficInput(BaseModel):
    date_time: datetime
    weather_main: str
    temp: float = Field(gt=0)
    rain_1h: float = Field(ge=0)
    snow_1h: float = Field(ge=0)
    clouds_all: int = Field(ge=0, le=100)
    is_holiday: int = Field(ge=0, le=1)


@app.get("/")
def home():
    return {
        "message": "Smart City Traffic Prediction API",
        "status": "Running"
    }


@app.post("/predict")
def predict_traffic(data: TrafficInput):
    try:
        dt = data.date_time

        hour = dt.hour
        day_of_week = dt.weekday()
        is_weekend = int(day_of_week >= 5)

        # Cyclical time encoding
        # IMPORTANT: Verify these formulas match training.
        hour_sin = math.sin(2 * math.pi * hour / 24)
        hour_cos = math.cos(2 * math.pi * hour / 24)

        day_sin = math.sin(2 * math.pi * day_of_week / 7)
        day_cos = math.cos(2 * math.pi * day_of_week / 7)

        # Start with the exact training feature columns
        features = {column: 0 for column in feature_columns}

        features.update({
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_sin": day_sin,
            "day_cos": day_cos,
            "is_holiday": data.is_holiday,
            "temp": data.temp,
            "rain_1h": data.rain_1h,
            "snow_1h": data.snow_1h,
            "clouds_all": data.clouds_all
        })

        # One-hot encode the weather condition
        weather_column = f"weather_{data.weather_main}"

        if weather_column not in feature_columns:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unknown weather category: {data.weather_main}. "
                    "Check the weather categories used during training."
                )
            )

        features[weather_column] = 1

        # Preserve exact training feature order
        input_df = pd.DataFrame([features], columns=feature_columns)

        prediction = model.predict(input_df)[0]

        return {
            "predicted_traffic_volume": round(float(prediction), 2),
            "model": "Random Forest Regressor",
            "version_label": "v2-candidate"
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

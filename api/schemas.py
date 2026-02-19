from pydantic import BaseModel, Field
from typing import Dict, Optional


class ForecastRequest(BaseModel):
    city: str = Field(..., example="New York", description="City name")


class CityInfo(BaseModel):
    city: str
    country: str = "Unknown"
    country_code: str = ""
    latitude: float = 0
    longitude: float = 0
    elevation: float = 0
    timezone: str = "UTC"
    population: int = 0
    admin1: str = ""


class ModelMetrics(BaseModel):
    mae: float
    rmse: float
    r2: float
    mape: float
    train_time: float
    directional_accuracy: float = 0.0


class ForecastResponse(BaseModel):
    city: str
    best_model: str
    forecast_days: int
    latest_temp: float
    predicted_temp: float
    predicted_change: float
    prediction_confidence: float = 0.0
    city_info: Optional[CityInfo] = None
    models: Dict[str, ModelMetrics]
    message: str

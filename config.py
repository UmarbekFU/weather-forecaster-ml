from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ── Open-Meteo API (free, no API key) ───────────────────────
OPEN_METEO_HISTORICAL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"

# ── Weather variables to fetch ───────────────────────────────
HOURLY_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "apparent_temperature", "pressure_msl", "surface_pressure",
    "cloud_cover", "wind_speed_10m", "wind_direction_10m",
    "wind_gusts_10m", "precipitation", "rain", "snowfall",
    "uv_index",
]

DAILY_VARS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "apparent_temperature_max", "apparent_temperature_min",
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "precipitation_hours", "wind_speed_10m_max", "wind_gusts_10m_max",
    "wind_direction_10m_dominant", "sunrise", "sunset",
    "uv_index_max", "et0_fao_evapotranspiration",
]

# ── ML settings ──────────────────────────────────────────────
FORECAST_DAYS = 7
LOOKBACK_YEARS = 3
FEATURE_WINDOW = 7
TRAIN_TEST_SPLIT = 0.85

# ── Wind direction bins ──────────────────────────────────────
WIND_DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
WIND_DIR_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]

# ── Popular cities ───────────────────────────────────────────
POPULAR_CITIES = [
    "New York", "London", "Tokyo", "Paris", "Sydney",
    "Dubai", "Singapore", "Toronto", "Berlin", "Mumbai",
]

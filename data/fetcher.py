"""Fetch weather data from Open-Meteo API (free, no API key)."""

import requests
import pandas as pd
from datetime import datetime, timedelta

from config import (
    OPEN_METEO_HISTORICAL, OPEN_METEO_FORECAST,
    OPEN_METEO_GEOCODING, DAILY_VARS, LOOKBACK_YEARS,
)

_geo_cache = {}


def geocode_city(city: str) -> dict:
    """Resolve city name → lat, lon, elevation, timezone, country."""
    key = city.strip().lower()
    if key in _geo_cache:
        return _geo_cache[key]

    resp = requests.get(OPEN_METEO_GEOCODING, params={
        "name": city, "count": 1, "language": "en", "format": "json",
    }, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    if not data.get("results"):
        raise ValueError(f"City not found: {city}")

    r = data["results"][0]
    info = {
        "name": r["name"],
        "country": r.get("country", "Unknown"),
        "country_code": r.get("country_code", ""),
        "latitude": r["latitude"],
        "longitude": r["longitude"],
        "elevation": r.get("elevation", 0),
        "timezone": r.get("timezone", "UTC"),
        "population": r.get("population", 0),
        "admin1": r.get("admin1", ""),
    }
    _geo_cache[key] = info
    return info


def fetch_historical_daily(city: str) -> pd.DataFrame:
    """Fetch historical daily weather data for the past LOOKBACK_YEARS."""
    geo = geocode_city(city)
    end = datetime.now() - timedelta(days=6)
    start = end - timedelta(days=365 * LOOKBACK_YEARS)

    resp = requests.get(OPEN_METEO_HISTORICAL, params={
        "latitude": geo["latitude"],
        "longitude": geo["longitude"],
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "daily": ",".join(DAILY_VARS),
        "timezone": geo["timezone"],
    }, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    if "daily" not in data:
        raise ValueError(f"No historical data returned for {city}")

    df = pd.DataFrame(data["daily"])
    df["time"] = pd.to_datetime(df["time"])
    df.set_index("time", inplace=True)
    df.dropna(subset=["temperature_2m_mean"], inplace=True)
    return df


def fetch_forecast(city: str) -> pd.DataFrame:
    """Fetch 7-day forecast from Open-Meteo."""
    geo = geocode_city(city)

    resp = requests.get(OPEN_METEO_FORECAST, params={
        "latitude": geo["latitude"],
        "longitude": geo["longitude"],
        "daily": ",".join(DAILY_VARS),
        "timezone": geo["timezone"],
        "forecast_days": 7,
    }, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if "daily" not in data:
        raise ValueError(f"No forecast data for {city}")

    df = pd.DataFrame(data["daily"])
    df["time"] = pd.to_datetime(df["time"])
    df.set_index("time", inplace=True)
    return df


def get_city_info(city: str) -> dict:
    """Get city metadata for display."""
    geo = geocode_city(city)
    return {
        "city": geo["name"],
        "country": geo["country"],
        "country_code": geo["country_code"],
        "latitude": round(geo["latitude"], 4),
        "longitude": round(geo["longitude"], 4),
        "elevation": geo["elevation"],
        "timezone": geo["timezone"],
        "population": geo["population"],
        "admin1": geo["admin1"],
    }

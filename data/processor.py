"""Feature engineering for weather forecasting."""

import numpy as np
import pandas as pd
from config import FEATURE_WINDOW, FORECAST_DAYS


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features for ML training."""
    df = df.copy()

    # ── Temporal features (cyclic encoding) ─────────────────
    day_of_year = df.index.dayofyear
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    df["week_sin"] = np.sin(2 * np.pi * df.index.isocalendar().week.astype(int) / 52)
    df["week_cos"] = np.cos(2 * np.pi * df.index.isocalendar().week.astype(int) / 52)

    # ── Temperature features ─────────────────────────────────
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    df["temp_mean_roll7"] = df["temperature_2m_mean"].rolling(FEATURE_WINDOW).mean()
    df["temp_mean_roll14"] = df["temperature_2m_mean"].rolling(14).mean()
    df["temp_mean_roll30"] = df["temperature_2m_mean"].rolling(30).mean()
    df["temp_std_roll7"] = df["temperature_2m_mean"].rolling(FEATURE_WINDOW).std()
    df["temp_diff_1d"] = df["temperature_2m_mean"].diff(1)
    df["temp_diff_7d"] = df["temperature_2m_mean"].diff(7)

    # ── Apparent temperature gap ─────────────────────────────
    if "apparent_temperature_max" in df.columns and "apparent_temperature_min" in df.columns:
        df["apparent_range"] = df["apparent_temperature_max"] - df["apparent_temperature_min"]
        df["feels_vs_actual"] = (
            (df["apparent_temperature_max"] + df["apparent_temperature_min"]) / 2
            - df["temperature_2m_mean"]
        )

    # ── Precipitation features ───────────────────────────────
    df["precip_roll7"] = df["precipitation_sum"].rolling(FEATURE_WINDOW).sum()
    df["precip_roll30"] = df["precipitation_sum"].rolling(30).sum()
    df["is_rainy"] = (df["precipitation_sum"] > 0.1).astype(int)
    df["rain_days_roll7"] = df["is_rainy"].rolling(FEATURE_WINDOW).sum()

    # ── Wind features ────────────────────────────────────────
    df["wind_speed_roll7"] = df["wind_speed_10m_max"].rolling(FEATURE_WINDOW).mean()
    if "wind_gusts_10m_max" in df.columns:
        df["gust_ratio"] = df["wind_gusts_10m_max"] / df["wind_speed_10m_max"].replace(0, np.nan)

    # ── UV features ──────────────────────────────────────────
    if "uv_index_max" in df.columns and df["uv_index_max"].notna().sum() > 30:
        df["uv_roll7"] = df["uv_index_max"].rolling(FEATURE_WINDOW).mean()

    # ── Daylight duration (from sunrise/sunset) ──────────────
    if "sunrise" in df.columns and "sunset" in df.columns:
        try:
            sunrise = pd.to_datetime(df["sunrise"])
            sunset = pd.to_datetime(df["sunset"])
            df["daylight_hours"] = (sunset - sunrise).dt.total_seconds() / 3600
            df["daylight_change"] = df["daylight_hours"].diff(1)
        except Exception:
            pass

    # ── Lag features ─────────────────────────────────────────
    for lag in [1, 2, 3, 7]:
        df[f"temp_lag_{lag}"] = df["temperature_2m_mean"].shift(lag)
        df[f"precip_lag_{lag}"] = df["precipitation_sum"].shift(lag)

    # ── Target: temperature N days ahead ─────────────────────
    df["target_temp"] = df["temperature_2m_mean"].shift(-FORECAST_DAYS)

    # Drop non-numeric & non-feature columns
    drop_cols = ["sunrise", "sunset"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Drop columns that are entirely NaN (e.g., uv_index_max in some regions)
    all_nan_cols = [c for c in df.columns if df[c].isna().all()]
    if all_nan_cols:
        df.drop(columns=all_nan_cols, inplace=True)

    # Fill remaining sparse NaN values rather than dropping rows
    df = df.ffill()
    df.dropna(inplace=True)
    return df


def get_feature_columns(df):
    """Return list of feature column names (exclude target + raw date cols)."""
    exclude = {"target_temp", "sunrise", "sunset"}
    return [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]

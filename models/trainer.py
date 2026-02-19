"""Train and evaluate weather forecasting models — v1000.0."""

import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    StackingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data.fetcher import fetch_historical_daily
from data.processor import add_weather_features, get_feature_columns
from config import TRAIN_TEST_SPLIT, FORECAST_DAYS, WIND_DIRS


def _directional_accuracy(y_true, y_pred):
    if len(y_true) < 2:
        return 0.0
    actual_dir = np.diff(y_true) > 0
    pred_dir = np.diff(y_pred) > 0
    return float(np.mean(actual_dir == pred_dir) * 100)


def _classify_weather(row):
    """Classify weather condition from daily data."""
    snow = row.get("snowfall_sum", 0) or 0
    rain = row.get("rain_sum", 0) or 0
    precip = row.get("precipitation_sum", 0) or 0
    wind = row.get("wind_speed_10m_max", 0) or 0

    if snow > 1:
        return "snow"
    if wind > 60:
        return "storm"
    if rain > 10 or precip > 10:
        return "heavy_rain"
    if rain > 0.5 or precip > 0.5:
        return "rain"
    if rain > 0 or precip > 0:
        return "drizzle"
    return "clear"


def _compute_climate_normals(df):
    """Compute monthly climate normals."""
    if "temperature_2m_mean" not in df.columns:
        return {}
    monthly = df.groupby(df.index.month)["temperature_2m_mean"]
    normals = {}
    for month in range(1, 13):
        if month in monthly.groups:
            grp = monthly.get_group(month)
            normals[month] = {
                "avg": round(float(grp.mean()), 1),
                "min": round(float(grp.min()), 1),
                "max": round(float(grp.max()), 1),
                "std": round(float(grp.std()), 1),
            }
    return normals


def _compute_wind_rose(df):
    """Compute wind rose data: direction bins x speed ranges."""
    if "wind_direction_10m_dominant" not in df.columns or "wind_speed_10m_max" not in df.columns:
        return {}
    dirs = df["wind_direction_10m_dominant"].dropna().values
    speeds = df["wind_speed_10m_max"].dropna().values
    n = min(len(dirs), len(speeds))
    dirs, speeds = dirs[:n], speeds[:n]

    bins = {}
    for d_name in WIND_DIRS:
        bins[d_name] = {"light": 0, "moderate": 0, "strong": 0, "storm": 0}

    for deg, spd in zip(dirs, speeds):
        idx = int(((deg + 22.5) % 360) / 45) % 8
        d_name = WIND_DIRS[idx]
        if spd < 20:
            bins[d_name]["light"] += 1
        elif spd < 40:
            bins[d_name]["moderate"] += 1
        elif spd < 60:
            bins[d_name]["strong"] += 1
        else:
            bins[d_name]["storm"] += 1

    return bins


def _compute_heatmap_data(df):
    """Compute month x year temperature heatmap."""
    if "temperature_2m_mean" not in df.columns:
        return {}
    df_copy = df[["temperature_2m_mean"]].copy()
    df_copy["year"] = df_copy.index.year
    df_copy["month"] = df_copy.index.month
    pivot = df_copy.groupby(["year", "month"])["temperature_2m_mean"].mean().unstack(fill_value=None)

    years = [int(y) for y in pivot.index.tolist()]
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    z = []
    for y in pivot.index:
        row = []
        for m in range(1, 13):
            val = pivot.loc[y, m] if m in pivot.columns else None
            row.append(round(float(val), 1) if val is not None and val == val else None)
        z.append(row)

    return {"years": years, "months": months, "values": z}


def train_and_evaluate(city):
    """Full pipeline: fetch -> features -> train -> evaluate -> predict."""
    raw_df = fetch_historical_daily(city)
    df = add_weather_features(raw_df)
    feature_cols = get_feature_columns(df)

    X = df[feature_cols].values
    y = df["target_temp"].values
    dates = df.index

    split_idx = int(len(X) * TRAIN_TEST_SPLIT)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    dates_test = dates[split_idx:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=18, min_samples_split=4,
            random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.08,
            subsample=0.8, random_state=42,
        ),
        "KNN": KNeighborsRegressor(n_neighbors=10, weights="distance", n_jobs=-1),
        "SVR": SVR(kernel="rbf", C=10, epsilon=0.5),
    }

    results = {
        "city": city,
        "models": {},
        "dates": [d.strftime("%Y-%m-%d") for d in dates_test],
        "actual": [round(float(v), 2) for v in y_test],
    }

    best_name, best_r2, best_model_obj = None, -999, None
    trained_models = {}

    for name, model in models.items():
        t0 = time.time()
        try:
            model.fit(X_train_s, y_train)
        except Exception:
            continue
        train_time = round(time.time() - t0, 3)

        preds = model.predict(X_test_s)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        mape = float(np.mean(np.abs((y_test - preds) / np.where(np.abs(y_test) < 0.01, 1, y_test))) * 100)
        dir_acc = _directional_accuracy(y_test, preds)

        results["models"][name] = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "mape": round(mape, 2),
            "train_time": train_time,
            "directional_accuracy": round(dir_acc, 1),
            "predictions": [round(float(v), 2) for v in preds],
        }
        trained_models[name] = model

        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_model_obj = model

    # Ensemble stacking
    if len(trained_models) >= 3:
        try:
            t0 = time.time()
            estimators = [(n, m) for n, m in trained_models.items() if n != "SVR"][:3]
            ensemble = StackingRegressor(
                estimators=estimators,
                final_estimator=Ridge(alpha=0.5),
                cv=3, n_jobs=-1,
            )
            ensemble.fit(X_train_s, y_train)
            train_time = round(time.time() - t0, 3)
            preds = ensemble.predict(X_test_s)

            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            r2 = float(r2_score(y_test, preds))
            mape = float(np.mean(np.abs((y_test - preds) / np.where(np.abs(y_test) < 0.01, 1, y_test))) * 100)
            dir_acc = _directional_accuracy(y_test, preds)

            results["models"]["Ensemble"] = {
                "mae": round(mae, 4), "rmse": round(rmse, 4),
                "r2": round(r2, 4), "mape": round(mape, 2),
                "train_time": train_time,
                "directional_accuracy": round(dir_acc, 1),
                "predictions": [round(float(v), 2) for v in preds],
            }
            if r2 > best_r2:
                best_r2, best_name, best_model_obj = r2, "Ensemble", ensemble
        except Exception:
            pass

    results["best_model"] = best_name

    # Feature importance
    if hasattr(best_model_obj, "feature_importances_"):
        imp = best_model_obj.feature_importances_
    elif hasattr(best_model_obj, "coef_"):
        imp = np.abs(best_model_obj.coef_)
    else:
        rf = trained_models.get("Random Forest")
        imp = rf.feature_importances_ if rf and hasattr(rf, "feature_importances_") else None

    if imp is not None:
        top_idx = np.argsort(imp)[-15:][::-1]
        results["feature_importance"] = {feature_cols[i]: round(float(imp[i]), 4) for i in top_idx}
    else:
        results["feature_importance"] = {}

    # Prediction intervals
    best_preds = np.array([float(v) for v in results["models"][best_name]["predictions"]])
    residuals = y_test - best_preds
    res_std = float(np.std(residuals))

    results["prediction_intervals"] = {
        "1_sigma_upper": [round(float(p + res_std), 2) for p in best_preds],
        "1_sigma_lower": [round(float(p - res_std), 2) for p in best_preds],
        "2_sigma_upper": [round(float(p + 2 * res_std), 2) for p in best_preds],
        "2_sigma_lower": [round(float(p - 2 * res_std), 2) for p in best_preds],
    }

    # Residual analysis
    results["residuals"] = {
        "values": [round(float(r), 2) for r in residuals],
        "mean": round(float(np.mean(residuals)), 3),
        "std": round(res_std, 3),
        "skew": round(float(pd.Series(residuals).skew()), 3),
        "kurtosis": round(float(pd.Series(residuals).kurtosis()), 3),
    }

    # Forward prediction
    last_row_s = scaler.transform(X[-1:].copy())
    predicted_temp = float(best_model_obj.predict(last_row_s)[0])
    latest_temp = float(df["temperature_2m_mean"].iloc[-1])

    results["predicted_temp"] = round(predicted_temp, 2)
    results["latest_temp"] = round(latest_temp, 2)
    temp_range = float(np.ptp(y_test)) if len(y_test) > 0 else 1.0
    results["prediction_confidence"] = round(max(0, min(100, (1 - res_std / max(temp_range, 1)) * 100)), 1)

    # Climate normals, wind rose, heatmap, weather conditions, anomalies
    results["climate_normals"] = _compute_climate_normals(raw_df)
    results["wind_rose"] = _compute_wind_rose(raw_df)
    results["heatmap"] = _compute_heatmap_data(raw_df)

    conditions = [_classify_weather(row) for _, row in raw_df.tail(30).iterrows()]
    results["recent_conditions"] = conditions

    normals = results["climate_normals"]
    anomalies = []
    if normals and "temperature_2m_mean" in raw_df.columns:
        for date, row in raw_df.tail(365).iterrows():
            m = date.month
            if m in normals:
                diff = float(row["temperature_2m_mean"]) - normals[m]["avg"]
                threshold = normals[m]["std"] * 2 if normals[m]["std"] > 0 else 5
                if abs(diff) > threshold:
                    anomalies.append({
                        "date": date.strftime("%Y-%m-%d"),
                        "temp": round(float(row["temperature_2m_mean"]), 1),
                        "normal": normals[m]["avg"],
                        "diff": round(diff, 1),
                        "type": "hot" if diff > 0 else "cold",
                    })
    results["anomalies"] = anomalies[-50:]

    return results, best_name, scaler, feature_cols, raw_df

import numpy as np
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import BASE_DIR, POPULAR_CITIES, FORECAST_DAYS
from data.fetcher import fetch_historical_daily, fetch_forecast, get_city_info
from data.processor import add_weather_features
from models.trainer import train_and_evaluate
from models.registry import store, get, list_cities
from api.schemas import ForecastRequest, ForecastResponse, CityInfo

app = FastAPI(
    title="WeatherForecaster ML",
    description="AI-powered weather forecasting with interactive dashboard",
    version="1000.0.0",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
async def dashboard_home(request: Request):
    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "popular_cities": POPULAR_CITIES,
    })


@app.get("/compare", response_class=HTMLResponse)
async def compare_page(request: Request):
    return templates.TemplateResponse("compare.html", {
        "request": request,
        "cities": list_cities(),
    })


@app.post("/api/forecast")
async def forecast(req: ForecastRequest):
    try:
        results, best_model, scaler, features, full_df = train_and_evaluate(req.city)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {e}")

    store(req.city, best_model, scaler, features, results, full_df)

    predicted_temp = results["predicted_temp"]
    latest_temp = results["latest_temp"]
    change = round(predicted_temp - latest_temp, 2)

    city_info = None
    try:
        info = get_city_info(req.city)
        city_info = CityInfo(**info)
    except Exception:
        pass

    model_metrics = {}
    for name, data in results["models"].items():
        model_metrics[name] = {
            "mae": data["mae"], "rmse": data["rmse"],
            "r2": data["r2"], "mape": data["mape"],
            "train_time": data["train_time"],
            "directional_accuracy": data.get("directional_accuracy", 0.0),
        }

    return ForecastResponse(
        city=results["city"],
        best_model=results["best_model"],
        forecast_days=FORECAST_DAYS,
        latest_temp=latest_temp,
        predicted_temp=predicted_temp,
        predicted_change=change,
        prediction_confidence=results.get("prediction_confidence", 0.0),
        city_info=city_info,
        models=model_metrics,
        message=f"Predicted {results['city']} temp in {FORECAST_DAYS}d using {results['best_model']}",
    )


def _safe_list(df, col):
    if col not in df.columns:
        return []
    vals = df[col].tolist()
    result = []
    for v in vals:
        if v is None or (isinstance(v, float) and v != v):
            result.append(None)
        else:
            try:
                result.append(round(float(v), 2))
            except (TypeError, ValueError):
                result.append(None)
    return result


@app.get("/api/chart-data/{city}")
async def chart_data(city: str):
    entry = get(city)
    if not entry:
        try:
            results, model, scaler, features, full_df = train_and_evaluate(city)
            store(city, model, scaler, features, results, full_df)
            entry = get(city)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    df = entry["full_df"]
    results = entry["results"]

    # Summary stats
    temp = df["temperature_2m_mean"].dropna() if "temperature_2m_mean" in df.columns else df["temperature_2m_max"].dropna()
    avg_temp = float(temp.mean())
    temp_std = float(temp.std())
    temp_max_ever = float(temp.max())
    temp_min_ever = float(temp.min())

    precip_total = float(df["precipitation_sum"].sum()) if "precipitation_sum" in df.columns else 0
    rainy_days = int((df["precipitation_sum"] > 0.1).sum()) if "precipitation_sum" in df.columns else 0
    snow_days = int((df["snowfall_sum"] > 0.1).sum()) if "snowfall_sum" in df.columns else 0

    avg_wind = float(df["wind_speed_10m_max"].mean()) if "wind_speed_10m_max" in df.columns else 0
    max_wind = float(df["wind_speed_10m_max"].max()) if "wind_speed_10m_max" in df.columns else 0

    return {
        "dates": [d.strftime("%Y-%m-%d") for d in df.index],
        "temp_max": _safe_list(df, "temperature_2m_max"),
        "temp_min": _safe_list(df, "temperature_2m_min"),
        "temp_mean": _safe_list(df, "temperature_2m_mean"),
        "apparent_temp_max": _safe_list(df, "apparent_temperature_max"),
        "apparent_temp_min": _safe_list(df, "apparent_temperature_min"),
        "precipitation": _safe_list(df, "precipitation_sum"),
        "rain": _safe_list(df, "rain_sum"),
        "snowfall": _safe_list(df, "snowfall_sum"),
        "wind_speed_max": _safe_list(df, "wind_speed_10m_max"),
        "wind_gusts_max": _safe_list(df, "wind_gusts_10m_max"),
        "wind_direction": _safe_list(df, "wind_direction_10m_dominant"),
        "uv_index": _safe_list(df, "uv_index_max"),
        "precipitation_hours": _safe_list(df, "precipitation_hours"),
        "prediction_dates": results["dates"],
        "actual_temps": results["actual"],
        "model_predictions": {
            name: data["predictions"]
            for name, data in results["models"].items()
        },
        "metrics": {
            name: {k: v for k, v in data.items() if k != "predictions"}
            for name, data in results["models"].items()
        },
        "best_model": results["best_model"],
        "feature_importance": results.get("feature_importance", {}),
        "prediction_intervals": results.get("prediction_intervals", {}),
        "residuals": results.get("residuals", {}),
        "climate_normals": results.get("climate_normals", {}),
        "wind_rose": results.get("wind_rose", {}),
        "heatmap": results.get("heatmap", {}),
        "recent_conditions": results.get("recent_conditions", []),
        "anomalies": results.get("anomalies", []),
        "summary_stats": {
            "avg_temp": round(avg_temp, 1),
            "temp_std": round(temp_std, 1),
            "temp_max_ever": round(temp_max_ever, 1),
            "temp_min_ever": round(temp_min_ever, 1),
            "total_precipitation_mm": round(precip_total, 1),
            "rainy_days": rainy_days,
            "snow_days": snow_days,
            "avg_wind_speed": round(avg_wind, 1),
            "max_wind_speed": round(max_wind, 1),
            "data_points": len(df),
            "date_range_start": df.index[0].strftime("%Y-%m-%d"),
            "date_range_end": df.index[-1].strftime("%Y-%m-%d"),
        },
    }


@app.get("/api/city-info/{city}")
async def city_info_endpoint(city: str):
    try:
        return get_city_info(city)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/forecast-7day/{city}")
async def forecast_7day(city: str):
    try:
        df = fetch_forecast(city)
        return {
            "dates": [d.strftime("%Y-%m-%d") for d in df.index],
            "temp_max": _safe_list(df, "temperature_2m_max"),
            "temp_min": _safe_list(df, "temperature_2m_min"),
            "temp_mean": _safe_list(df, "temperature_2m_mean"),
            "precipitation": _safe_list(df, "precipitation_sum"),
            "wind_speed": _safe_list(df, "wind_speed_10m_max"),
            "uv_index": _safe_list(df, "uv_index_max"),
            "snowfall": _safe_list(df, "snowfall_sum"),
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/cities")
async def trained_cities():
    return {"cities": list_cities()}


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "1000.0.0", "trained_cities": list_cities()}

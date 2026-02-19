# WeatherForecaster ML

AI-powered weather forecasting dashboard. Trains 6 ML models on 3 years of historical data from any city and generates 7-day predictions with confidence intervals.

## Run

```bash
pip install -r requirements.txt
python3 main.py
# Open http://localhost:8001
```

## What It Does

Enter any city name and the app will:

1. Fetch 3 years of daily weather data (Open-Meteo API, no key needed)
2. Engineer 40+ features (rolling stats, cyclic time encoding, lag features)
3. Train 6 models (Ridge, Random Forest, Gradient Boosting, KNN, SVR, Ensemble)
4. Show predictions with confidence bands, residual analysis, and model comparison

## Dashboard

- Weather hero with current conditions and 7-day forecast strip
- 8 metric cards with animated counters
- 5-tab chart system: Temperature, Precipitation, Climate & Wind, Predictions, Model Analysis
- Climate normals, wind rose, temperature heatmap, anomaly detection
- Cross-city comparison page with radar charts and leaderboard

## API

- `POST /api/forecast` — Train models and predict
- `GET /api/chart-data/{city}` — All chart data
- `GET /api/forecast-7day/{city}` — 7-day forecast
- `GET /api/city-info/{city}` — City metadata
- `GET /docs` — Interactive API docs

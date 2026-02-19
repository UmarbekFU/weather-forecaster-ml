"""In-memory storage for trained weather models."""

from typing import Optional

_store = {}


def store(city: str, model_name: str, scaler, features, results, full_df):
    _store[city.lower()] = {
        "model_name": model_name,
        "scaler": scaler,
        "features": features,
        "results": results,
        "full_df": full_df,
    }


def get(city: str) -> Optional[dict]:
    return _store.get(city.lower())


def list_cities():
    return list(_store.keys())

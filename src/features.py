from __future__ import annotations

import numpy as np
import pandas as pd


TARGET = "posted_rate"
ID_COLUMN = "load_id"
FULL_FEATURE_SET = "full"
SCENARIO_FEATURE_SET = "scenario"


def _haversine_miles(
    lat1: pd.Series,
    lon1: pd.Series,
    lat2: pd.Series,
    lon2: pd.Series,
) -> np.ndarray:
    radius_miles = 3958.7613
    lat1_rad = np.radians(lat1.astype(float))
    lon1_rad = np.radians(lon1.astype(float))
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    hav = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * radius_miles * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))


def build_features(frame: pd.DataFrame, feature_set: str = FULL_FEATURE_SET) -> pd.DataFrame:
    """Create deterministic model features without learning from future rows."""
    if feature_set not in {FULL_FEATURE_SET, SCENARIO_FEATURE_SET}:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    required = {"pickup", "delivery", "distance", "equipment", "weight", "date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    result = pd.DataFrame(index=frame.index)
    result["pickup"] = frame["pickup"].fillna("Unknown").astype(str)
    result["delivery"] = frame["delivery"].fillna("Unknown").astype(str)
    result["equipment"] = frame["equipment"].fillna("Unknown").astype(str)
    result["lane"] = result["pickup"] + "__TO__" + result["delivery"]

    distance = pd.to_numeric(frame["distance"], errors="coerce")
    raw_weight = pd.to_numeric(frame["weight"], errors="coerce")
    result["distance"] = distance
    result["weight"] = raw_weight.abs()
    result["weight_missing"] = raw_weight.isna().astype(int)
    result["weight_negative"] = raw_weight.lt(0).fillna(False).astype(int)
    result["weight_per_1000lb"] = result["weight"] / 1000.0
    result["distance_weight"] = distance * result["weight_per_1000lb"]

    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("date contains missing or invalid values")
    day_of_year = dates.dt.dayofyear.astype(float)
    day_of_week = dates.dt.dayofweek.astype(float)
    result["date_ordinal"] = (dates - pd.Timestamp("2025-01-01")).dt.days.astype(float)
    result["month"] = dates.dt.month.astype(int)
    result["day_of_week"] = day_of_week.astype(int)
    result["day_of_month"] = dates.dt.day.astype(int)
    result["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    result["day_of_year_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    result["day_of_year_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    result["day_of_week_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    result["day_of_week_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)

    if feature_set == FULL_FEATURE_SET:
        full_required = {
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "market_index",
            "quote_signal",
        }
        full_missing = full_required - set(frame.columns)
        if full_missing:
            raise ValueError(f"Missing full-model columns: {sorted(full_missing)}")

        for column in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
            result[column] = pd.to_numeric(frame[column], errors="coerce")
        market = pd.to_numeric(frame["market_index"], errors="coerce")
        quote = pd.to_numeric(frame["quote_signal"], errors="coerce")
        result["market_index"] = market
        result["market_index_missing"] = market.isna().astype(int)
        result["quote_signal"] = quote
        result["quote_signal_missing"] = quote.isna().astype(int)
        result["distance_market"] = distance * market
        result["distance_quote"] = distance * quote
        result["quote_market"] = quote * market
        result["haversine_miles"] = _haversine_miles(
            result["pickup_lat"],
            result["pickup_lon"],
            result["delivery_lat"],
            result["delivery_lon"],
        )
        result["route_factor"] = distance / result["haversine_miles"].clip(lower=1.0)

    return result


def categorical_columns(features: pd.DataFrame) -> list[str]:
    return [column for column in ["pickup", "delivery", "equipment", "lane"] if column in features]


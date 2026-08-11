from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import build_features, categorical_columns


RANDOM_SEED = 42


@dataclass(frozen=True)
class Fold:
    name: str
    validation_start: str
    validation_end: str


ROLLING_FOLDS = [
    Fold("2025-08", "2025-08-01", "2025-08-31"),
    Fold("2025-09", "2025-09-01", "2025-09-30"),
    Fold("2025-10", "2025-10-01", "2025-10-31"),
]


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def make_model(iterations: int = 1000, loss_function: str = "RMSE") -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        depth=8,
        learning_rate=0.045,
        loss_function=loss_function,
        eval_metric="MAE",
        l2_leaf_reg=8.0,
        random_strength=0.4,
        bootstrap_type="Bernoulli",
        subsample=0.85,
        random_seed=RANDOM_SEED,
        allow_writing_files=False,
        thread_count=-1,
        verbose=False,
    )


def fit_catboost(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame | None,
    feature_set: str,
    log_target: bool,
    iterations: int = 1000,
) -> tuple[CatBoostRegressor, int]:
    train_features = build_features(train_frame, feature_set)
    train_target = train_frame["posted_rate"].astype(float).to_numpy()
    fit_target = np.log1p(train_target) if log_target else train_target
    model = make_model(iterations=iterations)
    fit_kwargs: dict[str, object] = {
        "X": train_features,
        "y": fit_target,
        "cat_features": categorical_columns(train_features),
    }
    if validation_frame is not None:
        validation_features = build_features(validation_frame, feature_set)
        validation_target = validation_frame["posted_rate"].astype(float).to_numpy()
        fit_kwargs["eval_set"] = (
            validation_features,
            np.log1p(validation_target) if log_target else validation_target,
        )
        fit_kwargs["early_stopping_rounds"] = 120
        fit_kwargs["use_best_model"] = True
    model.fit(**fit_kwargs)
    best_iteration = model.get_best_iteration()
    if best_iteration is None or best_iteration < 0:
        best_iteration = iterations - 1
    return model, int(best_iteration + 1)


def predict_catboost(
    model: CatBoostRegressor,
    frame: pd.DataFrame,
    feature_set: str,
    log_target: bool,
) -> np.ndarray:
    values = np.asarray(model.predict(build_features(frame, feature_set)), dtype=float)
    if log_target:
        values = np.expm1(values)
    return np.maximum(values, 0.01)


def rate_per_mile_baseline(train_frame: pd.DataFrame, validation_frame: pd.DataFrame) -> np.ndarray:
    train = train_frame.copy()
    train["rate_per_mile"] = train["posted_rate"] / train["distance"].clip(lower=1.0)
    equipment_rpm = train.groupby("equipment")["rate_per_mile"].median()
    global_rpm = float(train["rate_per_mile"].median())
    rpm = validation_frame["equipment"].map(equipment_rpm).fillna(global_rpm).astype(float)
    return validation_frame["distance"].astype(float).to_numpy() * rpm.to_numpy()


def split_fold(frame: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(frame["date"])
    start = pd.Timestamp(fold.validation_start)
    end = pd.Timestamp(fold.validation_end)
    train = frame.loc[dates < start].copy()
    validation = frame.loc[dates.between(start, end)].copy()
    if train.empty or validation.empty:
        raise ValueError(f"Fold {fold.name} produced an empty partition")
    return train, validation


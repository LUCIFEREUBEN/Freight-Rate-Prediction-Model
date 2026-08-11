from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    predictions_path = Path("validation_predictions.csv")
    december_path = Path("data/december_chart_inputs.csv")
    chart_path = Path("scorer_results/candidate_december.png")
    report_path = Path("output/pdf/freight_rate_model_report.pdf")

    predictions = pd.read_csv(predictions_path)
    if list(predictions.columns) != ["load_id", "predicted_rate"]:
        raise AssertionError("Prediction columns or order are invalid")
    if len(predictions) != 12_000:
        raise AssertionError("Prediction file must contain 12,000 rows")
    expected_ids = {f"TE-{index:06d}" for index in range(1, 12_001)}
    if set(predictions["load_id"].astype(str)) != expected_ids:
        raise AssertionError("Prediction IDs do not match the required set")
    if predictions["load_id"].duplicated().any():
        raise AssertionError("Prediction IDs contain duplicates")
    rates = pd.to_numeric(predictions["predicted_rate"], errors="coerce")
    if rates.isna().any() or not np.isfinite(rates).all() or (rates <= 0).any():
        raise AssertionError("Final predicted rates must be finite and positive")

    december = pd.read_csv(december_path)
    expected_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]
    if list(december.columns) != expected_columns or len(december) != 31:
        raise AssertionError("December output shape or columns are invalid")
    december_dates = pd.to_datetime(december["date"], errors="coerce")
    expected_dates = pd.date_range("2025-12-01", "2025-12-31")
    if set(december_dates) != set(expected_dates):
        raise AssertionError("December output does not contain every required date")
    december_rates = pd.to_numeric(december["predicted_rate"], errors="coerce")
    if december_rates.isna().any() or not np.isfinite(december_rates).all() or (december_rates <= 0).any():
        raise AssertionError("December predicted rates must be finite and positive")

    for artifact in [chart_path, report_path]:
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise AssertionError(f"Required artifact is missing or empty: {artifact}")

    print("Submission validation passed.")
    print(f"- Final predictions: {len(predictions):,} rows")
    print(f"- December predictions: {len(december):,} rows")
    print(f"- Scorer chart: {chart_path}")
    print(f"- Report: {report_path}")


if __name__ == "__main__":
    main()


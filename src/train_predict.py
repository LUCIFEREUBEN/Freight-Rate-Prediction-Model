from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FULL_FEATURE_SET, SCENARIO_FEATURE_SET, build_features
from src.modeling import fit_catboost, predict_catboost


EXPECTED_ROWS = 12_000


def assert_final_predictions(frame: pd.DataFrame) -> None:
    if list(frame.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Final predictions must contain load_id,predicted_rate in that order")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} final rows, found {len(frame)}")
    if frame["load_id"].isna().any() or frame["load_id"].duplicated().any():
        raise ValueError("Final predictions contain missing or duplicate load_id values")
    rates = pd.to_numeric(frame["predicted_rate"], errors="coerce")
    if rates.isna().any() or not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("Final predictions must all be finite and positive")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train final freight-rate models and create outputs.")
    parser.add_argument("--train", default="data/train_test.csv")
    parser.add_argument("--validation", default="data/validation.csv")
    parser.add_argument("--template", default="data/validation_predictions_template.csv")
    parser.add_argument("--december-template", default="data/december_chart_inputs_template.csv")
    parser.add_argument("--predictions", default="validation_predictions.csv")
    parser.add_argument("--december-output", default="data/december_chart_inputs.csv")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--full-iterations", type=int, default=850)
    parser.add_argument("--scenario-iterations", type=int, default=850)
    parser.add_argument("--full-log-target", action="store_true")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    validation = pd.read_csv(args.validation)
    template = pd.read_csv(args.template)
    december = pd.read_csv(args.december_template)

    full_model, _ = fit_catboost(
        train,
        None,
        feature_set=FULL_FEATURE_SET,
        log_target=args.full_log_target,
        iterations=args.full_iterations,
    )
    validation_rates = predict_catboost(
        full_model,
        validation,
        feature_set=FULL_FEATURE_SET,
        log_target=args.full_log_target,
    )
    predicted_by_id = pd.DataFrame(
        {"load_id": validation["load_id"].astype(str), "predicted_rate": validation_rates}
    )
    final_predictions = template[["load_id"]].merge(
        predicted_by_id,
        on="load_id",
        how="left",
        validate="one_to_one",
    )
    final_predictions["predicted_rate"] = final_predictions["predicted_rate"].round(2)
    assert_final_predictions(final_predictions)
    final_predictions.to_csv(args.predictions, index=False)

    scenario_model, _ = fit_catboost(
        train,
        None,
        feature_set=SCENARIO_FEATURE_SET,
        log_target=False,
        iterations=args.scenario_iterations,
    )
    december_output = december.copy()
    december_output["predicted_rate"] = predict_catboost(
        scenario_model,
        december_output,
        feature_set=SCENARIO_FEATURE_SET,
        log_target=False,
    ).round(2)
    december_output.to_csv(args.december_output, index=False)

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    full_model.save_model(models_dir / "freight_rate_full.cbm")
    scenario_model.save_model(models_dir / "freight_rate_scenario.cbm")

    artifacts = Path(args.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    feature_importance = pd.DataFrame(
        {
            "feature": build_features(train, FULL_FEATURE_SET).columns,
            "importance": full_model.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(artifacts / "feature_importance.csv", index=False)
    metadata = {
        "training_rows": len(train),
        "validation_rows": len(validation),
        "full_feature_count": build_features(train, FULL_FEATURE_SET).shape[1],
        "scenario_feature_count": build_features(train, SCENARIO_FEATURE_SET).shape[1],
        "full_iterations": args.full_iterations,
        "scenario_iterations": args.scenario_iterations,
        "full_log_target": args.full_log_target,
        "prediction_min": float(final_predictions["predicted_rate"].min()),
        "prediction_max": float(final_predictions["predicted_rate"].max()),
        "prediction_mean": float(final_predictions["predicted_rate"].mean()),
    }
    (artifacts / "final_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Created {args.predictions} with {len(final_predictions):,} rows")
    print(f"Created {args.december_output} with {len(december_output):,} rows")
    print(f"Saved models to {models_dir}")


if __name__ == "__main__":
    main()


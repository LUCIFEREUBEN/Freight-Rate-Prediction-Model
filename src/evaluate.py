from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.features import FULL_FEATURE_SET, SCENARIO_FEATURE_SET
from src.modeling import (
    ROLLING_FOLDS,
    fit_catboost,
    predict_catboost,
    rate_per_mile_baseline,
    regression_metrics,
    split_fold,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chronological model evaluation.")
    parser.add_argument("--train", default="data/train_test.csv")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()

    data = pd.read_csv(args.train)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    best_iterations: dict[str, list[int]] = {}

    candidates = [
        ("catboost_full_raw", FULL_FEATURE_SET, False),
        ("catboost_full_log", FULL_FEATURE_SET, True),
        ("catboost_scenario_raw", SCENARIO_FEATURE_SET, False),
    ]

    for fold in ROLLING_FOLDS:
        train_fold, validation_fold = split_fold(data, fold)
        actual = validation_fold["posted_rate"].to_numpy()
        baseline = rate_per_mile_baseline(train_fold, validation_fold)
        rows.append(
            {
                "model": "equipment_rate_per_mile_baseline",
                "fold": fold.name,
                "train_rows": len(train_fold),
                "validation_rows": len(validation_fold),
                "best_iterations": 0,
                **regression_metrics(actual, baseline),
            }
        )

        for model_name, feature_set, log_target in candidates:
            model, best_iteration = fit_catboost(
                train_fold,
                validation_fold,
                feature_set=feature_set,
                log_target=log_target,
                iterations=args.iterations,
            )
            predictions = predict_catboost(
                model,
                validation_fold,
                feature_set=feature_set,
                log_target=log_target,
            )
            rows.append(
                {
                    "model": model_name,
                    "fold": fold.name,
                    "train_rows": len(train_fold),
                    "validation_rows": len(validation_fold),
                    "best_iterations": best_iteration,
                    **regression_metrics(actual, predictions),
                }
            )
            best_iterations.setdefault(model_name, []).append(best_iteration)
            print(
                f"{fold.name} | {model_name} | "
                f"MAE={rows[-1]['mae']:.2f} RMSE={rows[-1]['rmse']:.2f} "
                f"R2={rows[-1]['r2']:.4f} iterations={best_iteration}"
            )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "cv_metrics.csv", index=False)
    summary = (
        metrics.groupby("model", as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
        )
        .sort_values("mae_mean")
    )
    summary.to_csv(output / "cv_summary.csv", index=False)
    recommended_iterations = {
        name: int(round(sum(values) / len(values))) for name, values in best_iterations.items()
    }
    (output / "recommended_iterations.json").write_text(
        json.dumps(recommended_iterations, indent=2), encoding="utf-8"
    )
    print("\nRolling validation summary")
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved evaluation artifacts to {output}")


if __name__ == "__main__":
    main()


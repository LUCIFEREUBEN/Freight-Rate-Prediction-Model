from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAVY = "#073B4C"
TEAL = "#087E8B"
CORAL = "#E45756"
GOLD = "#F2B134"
LIGHT = "#E8F1F2"
GRAY = "#61747A"


def finish_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    train = pd.read_csv(root / "data" / "train_test.csv", parse_dates=["date"])
    validation = pd.read_csv(root / "data" / "validation.csv", parse_dates=["date"])
    cv = pd.read_csv(root / "artifacts" / "cv_metrics.csv")
    importance = pd.read_csv(root / "artifacts" / "feature_importance.csv")
    figures = root / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelcolor": NAVY,
            "axes.edgecolor": "#9CB0B5",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
        }
    )

    cap = float(train["posted_rate"].quantile(0.99))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.hist(train["posted_rate"].clip(upper=cap), bins=45, color=TEAL, alpha=0.9)
    ax.axvline(train["posted_rate"].median(), color=CORAL, linewidth=2, label="Median")
    ax.set_title("Posted-rate distribution (display capped at 99th percentile)", loc="left")
    ax.set_xlabel("Posted rate ($)")
    ax.set_ylabel("Loads")
    ax.grid(axis="y", color=LIGHT, linewidth=0.8)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, figures / "target_distribution.png")

    monthly = (
        train.assign(month=train["date"].dt.to_period("M").astype(str))
        .groupby("month")["posted_rate"]
        .agg(["mean", "median"])
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(monthly["month"], monthly["mean"], marker="o", color=TEAL, label="Mean")
    ax.plot(monthly["month"], monthly["median"], marker="o", color=NAVY, label="Median")
    ax.set_title("Freight-rate level by month", loc="left")
    ax.set_ylabel("Posted rate ($)")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", color=LIGHT, linewidth=0.8)
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, figures / "monthly_rates.png")

    labels = {
        "equipment_rate_per_mile_baseline": "Rate/mile baseline",
        "catboost_full_raw": "Full CatBoost (raw)",
        "catboost_full_log": "Full CatBoost (log)",
        "catboost_scenario_raw": "Scenario CatBoost",
    }
    model_order = list(labels)
    fold_order = ["2025-08", "2025-09", "2025-10"]
    pivot = cv.pivot(index="fold", columns="model", values="mae").reindex(fold_order)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(fold_order))
    width = 0.19
    colors = [GRAY, GOLD, TEAL, NAVY]
    for index, model in enumerate(model_order):
        ax.bar(
            x + (index - 1.5) * width,
            pivot[model],
            width,
            label=labels[model],
            color=colors[index],
        )
    ax.set_title("Chronological validation MAE by future month", loc="left")
    ax.set_ylabel("MAE ($; lower is better)")
    ax.set_xticks(x, ["August", "September", "October"])
    ax.grid(axis="y", color=LIGHT, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, figures / "cv_mae.png")

    top = importance.head(12).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.barh(top["feature"], top["importance"], color=TEAL)
    ax.set_title("Final full-model feature importance", loc="left")
    ax.set_xlabel("CatBoost importance")
    ax.grid(axis="x", color=LIGHT, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, figures / "feature_importance.png")

    quality_rows = []
    for dataset_name, frame in [("development", train), ("final_validation", validation)]:
        quality_rows.extend(
            [
                {
                    "dataset": dataset_name,
                    "issue": "missing_weight",
                    "count": int(frame["weight"].isna().sum()),
                },
                {
                    "dataset": dataset_name,
                    "issue": "negative_weight",
                    "count": int((frame["weight"] < 0).sum()),
                },
                {
                    "dataset": dataset_name,
                    "issue": "missing_market_index",
                    "count": int(frame["market_index"].isna().sum()),
                },
            ]
        )
    pd.DataFrame(quality_rows).to_csv(root / "artifacts" / "data_quality_summary.csv", index=False)

    unseen_pickups = sorted(set(validation["pickup"]) - set(train["pickup"]))
    overview = {
        "development_rows": len(train),
        "final_validation_rows": len(validation),
        "development_start": str(train["date"].min().date()),
        "development_end": str(train["date"].max().date()),
        "final_validation_start": str(validation["date"].min().date()),
        "final_validation_end": str(validation["date"].max().date()),
        "target_mean": float(train["posted_rate"].mean()),
        "target_median": float(train["posted_rate"].median()),
        "target_min": float(train["posted_rate"].min()),
        "target_max": float(train["posted_rate"].max()),
        "unseen_validation_cities": unseen_pickups,
        "unseen_validation_city_count": len(unseen_pickups),
    }
    (root / "artifacts" / "eda_overview.json").write_text(
        json.dumps(overview, indent=2), encoding="utf-8"
    )
    print(f"Created report figures in {figures}")


if __name__ == "__main__":
    main()


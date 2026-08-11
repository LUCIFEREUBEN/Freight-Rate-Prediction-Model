# Freight Rate Prediction

An end-to-end machine-learning solution for predicting posted freight rates. The repository includes chronological model validation, reproducible feature engineering, final predictions for 12,000 future loads, and the fixed December scenario required by the supplied scorer.

## Results

The labeled development set covers January through October 2025, while the unlabeled final set covers November and December. Model selection therefore uses three rolling-origin folds rather than a random split.

| Model | Mean MAE | Mean RMSE | Mean R2 |
|---|---:|---:|---:|
| Equipment rate-per-mile baseline | $233.25 | $669.52 | 0.803 |
| Full CatBoost, raw target | $126.99 | $629.64 | 0.826 |
| **Full CatBoost, log target** | **$113.53** | $629.02 | 0.826 |
| December-compatible CatBoost | $125.95 | **$627.76** | **0.827** |

The selected full model reduces mean MAE by approximately 51% relative to the baseline. These are out-of-time development metrics; Spotter calculates final performance after submission.

## Validation design

| Fold | Training window | Validation window |
|---|---|---|
| August | Jan 1-Jul 31 | Aug 1-Aug 31 |
| September | Jan 1-Aug 31 | Sep 1-Sep 30 |
| October | Jan 1-Sep 30 | Oct 1-Oct 31 |

This mirrors production inference on future dates and avoids the optimistic leakage that a random split would introduce.

## Data treatment and features

- `load_id` is retained only for output alignment and is never used as a feature.
- Negative weights are converted to their absolute magnitude and receive an anomaly flag.
- Missing weight and market-index values receive explicit missingness indicators; CatBoost handles the numerical missing values.
- Dates are converted into trend, calendar, and cyclical features.
- Route features include origin, destination, lane, supplied distance, haversine distance, and a route factor.
- Interaction features include distance with quote signal, market index, and weight.
- Categorical features are handled natively by CatBoost.
- The rate target is modeled in log space to reduce the influence of the long right tail and transformed back into dollars for evaluation and prediction.

The 31-row December input does not provide coordinates, market index, or quote signal. A companion model is therefore trained using only the feature contract available for that scenario. This distinction is explicit and prevents invented future market values.

## Repository structure

```text
.
|-- data/
|   |-- train_test.csv
|   |-- validation.csv
|   |-- validation_predictions_template.csv
|   |-- december_chart_inputs_template.csv
|   `-- december_chart_inputs.csv
|-- src/
|   |-- features.py
|   |-- modeling.py
|   |-- evaluate.py
|   |-- train_predict.py
|   `-- make_artifacts.py
|-- artifacts/
|-- models/
|-- reports/
|-- output/pdf/freight_rate_model_report.pdf
|-- scorer_results/candidate_december.png
|-- score.py
|-- requirements.txt
`-- validation_predictions.csv
```

## Reproduce the solution

Python 3.12 is recommended.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run chronological evaluation:

```bash
python -m src.evaluate --iterations 800
```

Train final models and create both prediction files:

```bash
python -m src.train_predict \
  --full-log-target \
  --full-iterations 500 \
  --scenario-iterations 400
```

Generate report figures:

```bash
python -m src.make_artifacts
```

Validate the two required files and create the official December chart:

```bash
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
```

Successful scorer output includes:

```text
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results/candidate_december.png
```

Run the final repository-level checks:

```bash
python -m src.validate_submission
```

## Required outputs

- `validation_predictions.csv` contains exactly `load_id,predicted_rate` and 12,000 unique IDs.
- `data/december_chart_inputs.csv` contains one positive prediction for every day in December 2025.
- `scorer_results/candidate_december.png` is generated directly by the supplied `score.py`.
- `output/pdf/freight_rate_model_report.pdf` is the submission report.

## Reproducibility

- Fixed random seed: `42`
- Dependencies are pinned in `requirements.txt`
- All train-derived transformations are recreated deterministically in `src/features.py`
- Output rows are merged to the supplied template by `load_id` rather than assuming positional alignment
- Final predictions are checked for exact row count, uniqueness, finiteness, and positivity before writing

## Limitations

The final November-December labels are intentionally unavailable, so reported performance is limited to rolling out-of-time validation. The feature-importance values describe model usage, not causal relationships. The December chart is a controlled scenario with only the date changing and should not be interpreted as a complete market forecast.

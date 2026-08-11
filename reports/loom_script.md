# Loom Walkthrough Script (2-3 minutes)

## 0:00-0:20 - Objective

"This project predicts posted freight rates for 12,000 future loads. The development data covers January through October 2025, and the final loads cover November and December, so I treated this as a future forecasting problem rather than using a random split."

Show: repository README and file structure.

## 0:20-0:50 - Exploration and data quality

"The labeled set contains 48,000 loads. Distance is the dominant driver, while equipment, geography, market signals, weight, and seasonality add useful context. The target is right-skewed, with a small number of high-rate long-distance loads. I also found missing and negative weights, missing market-index values, and eight cities that only appear in the final set."

"I preserved weight magnitude by taking the absolute value of negative weights and added anomaly and missingness flags. Missing numeric values remain explicit for CatBoost. Latitude and longitude help the model generalize when city categories are unseen."

Show: `reports/figures/target_distribution.png` and the data-quality section of the report.

## 0:50-1:25 - Validation

"I used three rolling-origin folds: train through July and validate August, train through August and validate September, then train through September and validate October. This matches the real deployment direction and prevents future information from leaking into model selection."

"The equipment rate-per-mile baseline produced a mean MAE of about $233. The selected log-target CatBoost reduced mean MAE to about $114, an improvement of roughly 51%, with a mean R-squared of 0.826."

Show: `reports/figures/cv_mae.png` or the README results table.

## 1:25-1:55 - Model and features

"The final model uses CatBoost because it handles nonlinear relationships, missing numerical values, and categorical route fields without global target encoding. Features include distance, haversine distance, lane and equipment, calendar variables, cleaned weight, and distance interactions with the quote and market signals. The target is trained in log space and converted back to dollars."

Show: `src/features.py`, `src/modeling.py`, and `reports/figures/feature_importance.png`.

## 1:55-2:20 - December scenario

"The fixed December file has a smaller feature contract and does not include coordinates or market signals. I trained a transparent companion model using only the columns available in that scenario, rather than inventing future market values. The supplied scorer validated all 12,000 final rows and all 31 December rows and generated this chart."

Show: `scorer_results/candidate_december.png`.

## 2:20-2:40 - Reproducibility and close

"The repository pins dependencies, fixes the random seed, merges predictions by load ID, and checks row count, uniqueness, finiteness, and positivity. The README contains the complete evaluation, training, prediction, and scoring commands."

Show: final section of README and `validation_predictions.csv`.


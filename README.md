# Spotter Freight Rate Prediction Challenge

## Problem Statement

Predict the freight `posted_rate` (in USD) for truckload shipments using historical load attributes, geographic lane coordinates, equipment type, shipment weight, calendar date, and market conditions. The solution must:

1. Train and validate strictly without future or target leakage on `data/train_test.csv` (`2025-01-01` to `2025-10-31`, 48,000 rows).
2. Generate positive, finite predictions for all 12,000 future loads in `data/validation.csv` (`2025-11-01` to `2025-12-31`) matching `data/validation_predictions_template.csv` as `validation_predictions.csv`.
3. Predict daily rates for 31 fixed-lane December 2025 inputs (`Lexington -> Fort Wayne`, 360 miles, `Dry Van`, 32,000 lb) in `data/december_chart_inputs.csv`.
4. Pass all format and schema checks in the untouched official `score.py` and generate `scorer_results/candidate_december.png` (`score.py` validates output formatting and creates the chart; hidden ground-truth accuracy is calculated separately by Spotter after submission).

## Project Overview

Rather than predicting raw dollar amounts directly (which skews regression loss toward ultra-long hauls), our pipeline models **rate-per-mile** (`posted_rate / distance`) and reconstructs the dollar prediction via `predicted_rpm * distance`. This stabilizes variance across short-haul (145-mile) and cross-country (2,900-mile) loads and eliminates step-function distance errors.

Two purpose-built, leakage-free models are trained:
- **Full-Feature Primary Model (`Random_Forest`)** for `validation.csv`: Uses distance transforms, corrected weights, equipment interactions, Haversine & bearing geometry (which generalize to the **8 cities in `validation.csv` unseen during training**), cyclical calendar features (`doy_sin`, `doy_cos`, `dow_sin`, `dow_cos`), and same-day imputed `market_index`.
- **Reduced-Feature December Model (`Reduced_LightGBM`)** for `december_chart_inputs.csv`: Uses **only the 6 columns natively present** in the December input file (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`) plus out-of-fold Bayesian-smoothed city/route residuals—avoiding any fabrication of `market_index`, `quote_signal`, or coordinates.

## Dataset Description

| Dataset | Rows | Columns | Date Range | Notes |
| --- | ---: | ---: | --- | --- |
| `data/train_test.csv` | 48,000 | 14 | 2025-01-01 to 2025-10-31 | Labeled development data (`posted_rate` range: $57.22 to $25,533.00; median $2,030.76) |
| `data/validation.csv` | 12,000 | 13 | 2025-11-01 to 2025-12-31 | Unlabeled future loads; includes 8 cities (736 routes) not present in `train_test.csv` |
| `data/validation_predictions_template.csv` | 12,000 | 2 | — | ID template (`TE-000001` through `TE-012000`) |
| `data/december_chart_inputs.csv` | 31 | 7 | 2025-12-01 to 2025-12-31 | Fixed lane: Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb |

## Installation & Fresh-Clone Setup Instructions (Windows / Cross-Platform)

```powershell
# 1. Clone the repository and enter the project directory
git clone <your-repo-url>
cd Spotter-Freight-Rate-Prediction

# 2. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Placing Original Assessment Files After a Fresh Clone

Because employer-provided datasets are excluded by `.gitignore`, place the four supplied CSV files into `data/` using the official README filenames and keep `score.py` at the repository root:

| Original Assessment Filename | Required Destination Path |
| --- | --- |
| `train-test.csv` | `data/train_test.csv` |
| `validation.csv` | `data/validation.csv` |
| `validation-predictions-template.csv` | `data/validation_predictions_template.csv` |
| `december-chart-inputs.csv` | `data/december_chart_inputs.csv` |
| `score.py` | `score.py` *(already included unmodified at repo root)* |

## Folder Structure

```text
Spotter-Freight-Rate-Prediction/
├── original_assessment/         # Untouched copies of all 8 original assessment files
├── data/                        # Working CSV copies following official README naming
├── src/
│   ├── __init__.py
│   ├── config.py                # Centralized paths, column definitions, and random seed (42)
│   ├── explore.py               # Exploratory data analysis, leakage audit, and EDA charts
│   ├── preprocessing.py         # Leakage-free cleaning, abs(weight) fix, same-day market_index imputation
│   ├── features.py              # Full & reduced feature builders, Haversine geometry, OOF city/route encoder
│   ├── model_wrapper.py         # RatePerMileModelWrapper and baseline estimator
│   ├── train.py                 # Expanding-window CV tuning, Sep-Oct holdout comparison, final training
│   ├── evaluate.py              # Chronological splits, MAE/RMSE/MAPE/R2, subgroup & residual plots
│   ├── predict.py               # Generates validation_predictions.csv & fills december_chart_inputs.csv
│   └── build_report.py          # Generates reports/Spotter_Freight_Rate_Prediction_Report.pdf
├── models/                      # Serialized final model bundles (full & December)
├── results/                     # Genuine CSV/JSON metrics, EDA findings, CV & ablation tables
├── visualizations/              # EDA and model diagnostic PNG charts
├── reports/                     # PDF report, Interview_Preparation.md, FINAL_AUDIT.md
├── scorer_results/              # Official scorer output (candidate_december.png)
├── tests/                       # Automated pytest suite verifying pipeline invariants
├── score.py                     # Untouched official validation and charting script
├── run_pipeline.py              # End-to-end reproducible runner
├── requirements.txt
├── README.md
├── .gitignore
└── LOOM_SCRIPT.md
```

## Data-Quality Findings

1. **`quote_signal` Target-Leakage & Feature-Degradation Audit**:
   - On clean training rows, `quote_signal` correlates at `+0.97` to `+0.996` with `rate_per_mile` in Jan, Feb, Mar, Jun, and Sep, **flips sign to `-0.98` to `-0.994`** in Apr, May, Jul, and Oct, and **degrades to uncorrelated noise in August 2025 (`corr = -0.021` with `rate_per_mile`, `corr = +0.013` with `distance`)**.
   - Because November–December `posted_rate` labels are unavailable in `validation.csv`, we cannot directly confirm whether `quote_signal` correlates with the target in Nov–Dec; however, its feature diagnostics (`std = 0.22`, `corr(quote_signal, distance) = +0.017` in Nov and `+0.006` in Dec) match August 2025 rather than the informative months.
   - **Ablation Evidence**: On Fold 3 (`2025-08`), including `quote_signal` degraded LightGBM MAE from **$86.55 to $154.84** (+78.9% error). We therefore **exclude `quote_signal` completely**.
2. **Negative Weights (Experimental Residual Evidence)**:
   - 292 rows in `train_test.csv` and 145 rows in `validation.csv` have negative `weight` values (e.g., `-47500.0`). While we cannot definitively confirm the upstream cause of these negative values, experimental residual testing on clean training rows showed MAE of **$454.10** with raw negative weights vs **$101.72** (mean residual `-$0.12`) after applying `abs(weight)`. We therefore apply `abs(weight)` and retain a `weight_was_negative` indicator.
3. **Missing `weight` and `market_index`**:
   - `weight` is missing in 300 training rows (0.625%) and 165 validation rows (1.375%) -> imputed with equipment-specific training medians.
   - `market_index` is missing in 374 training rows (0.779%) and 249 validation rows (2.075%). Because `market_index` is a daily macro index (within-day std `0.025` vs overall std `0.168`) that shifted from `1.083` (Jan–Oct) to `0.927` (Nov–Dec), imputing missing validation rows with the training global mean would introduce a `+0.156` bias. We impute missing `market_index` from **same-date exogenous peers**, falling back to the training median only if an entire day is missing. *(Inference Assumption: same-date imputation assumes batch scoring with same-date peers—`validation.csv` provides ~197 loads/day across 61 dates; single-row real-time scoring would fall back to the training median unless paired with a daily market-index lookup.)*
4. **Suspected Target Anomalies (~1.21%)**:
   - In `train_test.csv` (48,000 rows), **583 rows (1.21%)** exhibit extreme rate-per-mile values (`266` rows `< $0.80/mi` and `317` rows `> $5.00/mi`—comprising `270` rows `> $6.00/mi` plus `47` rows in `$5.00–$6.00/mi`, which is why the stricter `> $6.00/mi` EDA tail count is `536`). Excluding these 583 suspected anomalies **strictly inside the training fold** (leaving **47,417** eligible rows for final training, while never filtering validation/holdout evaluation rows) cut LightGBM Sep–Oct holdout MAE from **$146.60 to $124.91**.
5. **Unseen Cities in Validation**:
   - `validation.csv` introduces 8 cities (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) and 736 routes unseen in `train_test.csv`. Our primary model relies on continuous coordinates, Haversine distance, and bearing rather than city one-hot encoding.
6. **`load_id` Ordering**:
   - `load_id` correlates `1.000` with `date` (pure sequential ID) and is excluded as a predictive feature.

## Feature Engineering

- **Scale & Physics**: `distance`, `log_distance`, `sqrt_distance`, `inv_distance`, `weight_clean`, `log_weight`, `weight_per_mile`, missing/sign-flip flags.
- **Equipment Interactions**: One-hot `Dry Van`, `Flatbed`, `Reefer` plus `distance * equipment` terms.
- **Cyclical Calendar Features**: `day_of_week`, `day_of_month`, `is_weekend`, `is_month_start`, `is_month_end`, and sine/cosine encodings for day-of-week, day-of-month, and day-of-year (`doy_sin`, `doy_cos`, which improved holdout MAE by over **$46**).
- **Geography & Market (Full Mode)**: `haversine_miles`, `circuity_ratio`, `lat_diff`, `lon_diff`, `abs_lat_diff`, `abs_lon_diff`, `mid_lat`, `mid_lon`, `bearing_sin`, `bearing_cos`, `market_index_clean`, `distance_x_market_index`, `log_dist_x_market_index`.
- **Training-Only OOF City/Route Residual Encoding (Reduced December Mode)**: 5-fold out-of-fold Bayesian-smoothed `rate_per_mile` residuals for `pickup`, `delivery`, and `route`.

## Validation Methodology

Because `validation.csv` covers strictly future dates (`2025-11-01` to `2025-12-31`), random K-Fold splitting would leak future market regimes. We use a two-stage chronological framework inside `train_test.csv`:
1. **Expanding-Window Temporal CV (Jan–Aug 2025)** for hyperparameter tuning:
   - Fold 1: Train `2025-01-01..2025-05-31` (24,023 rows) -> Validate `2025-06` (4,783 rows)
   - Fold 2: Train `2025-01-01..2025-06-30` (28,806 rows) -> Validate `2025-07` (4,912 rows)
   - Fold 3: Train `2025-01-01..2025-07-31` (33,718 rows) -> Validate `2025-08` (4,759 rows)
2. **Model Comparison and Selection Holdout (Sep–Oct 2025)**:
   - Train `2025-01-01..2025-08-31` (38,477 rows) -> Model Comparison & Selection Holdout `2025-09-01..2025-10-31` (9,523 rows), matching the 2-month future horizon and lower `market_index` (~0.93) of `validation.csv`. All imputer medians, encoders, and scalers are fitted strictly within each training split.

*Note: Spotter's official evaluation metric is not specified in the assessment instructions; we report MAE, RMSE, guarded MAPE, and R-squared together.*

## Model Comparison (Sep–Oct 2025 Model Comparison & Selection Holdout, n = 9,523)

| Model | Train MAE ($) | Holdout MAE ($) | Holdout RMSE ($) | Holdout MAPE (%) | Holdout R2 | Fit Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random_Forest** | 77.58 | **118.52** | **637.22** | **5.187** | **0.8256** | 10.14 |
| XGBoost_Tuned | 81.46 | 124.06 | 638.35 | 5.328 | 0.8250 | 2.96 |
| XGBoost | 79.70 | 124.17 | 638.55 | 5.337 | 0.8249 | 3.69 |
| LightGBM | 80.89 | 124.91 | 638.59 | 5.343 | 0.8249 | 1.35 |
| HistGradientBoosting | 81.32 | 124.96 | 638.83 | 5.345 | 0.8248 | 2.41 |
| LightGBM_Tuned | 81.61 | 125.15 | 638.87 | 5.345 | 0.8247 | 1.41 |
| Ridge_Regression | 96.54 | 146.21 | 644.80 | 6.290 | 0.8215 | 0.17 |
| Baseline_Equip_Median_RPM | 233.61 | 229.10 | 670.66 | 10.487 | 0.8069 | 0.09 |

### Training-Only Outlier Exclusion vs. Retention Ablation (`results/outlier_ablation.csv`)

Evaluated on the identical unfiltered `Sep–Oct 2025` holdout (`n = 9,523`):

| Model | Exclude Extreme Train Outliers? | Holdout MAE ($) | Holdout RMSE ($) | Holdout MAPE (%) | Holdout R2 |
| --- | :---: | ---: | ---: | ---: | ---: |
| Random_Forest | **True** | **118.52** | 637.22 | **5.187%** | 0.8256 |
| Random_Forest | False | 124.18 | **636.81** | 5.473% | **0.8259** |
| XGBoost_Tuned *(config 2)* | **True** | **122.66** | **637.91** | **5.261%** | **0.8253** |
| XGBoost_Tuned *(config 2)* | False | 132.42 | 638.09 | 5.874% | 0.8252 |
| LightGBM | **True** | **124.91** | **638.59** | **5.343%** | **0.8249** |
| LightGBM | False | 138.72 | 640.32 | 6.102% | 0.8239 |

*Configuration Note:* In `model_comparison.csv`, `XGBoost_Tuned` used CV-selected config 0 (`n_estimators=400, max_depth=5, min_child_weight=15, subsample=0.85`, MAE `$124.06`). In `outlier_ablation.csv`, `XGBoost_Tuned` used CV candidate config 2 (`n_estimators=450, max_depth=6, min_child_weight=20, subsample=0.80`, MAE `$122.66` with outlier exclusion vs `$132.42` without). Across all tested models, excluding suspected extreme training outliers improved MAE and MAPE consistently (`Random_Forest` MAE `$118.52` vs `$124.18`; `Random_Forest` RMSE was `$0.41` higher when excluding outliers).

## Final Model Selection

**`Random_Forest` (150 trees, `max_depth=16`, `min_samples_leaf=8`, `max_features=0.75`)** achieved the best performance across **every** holdout metric (`MAE = $118.52`, `RMSE = $637.22`, `MAPE = 5.187%`, `R2 = 0.8256`), outperforming tuned gradient boosters by `$5.54` MAE while maintaining steady generalization across Dry Van (`$114.94` MAE), Flatbed (`$115.79` MAE), and Reefer (`$128.54` MAE). Bagging independent deep trees reduces variance under the `market_index` shift between summer (`1.28–1.30`) and autumn (`0.89–0.96`).

## December Prediction Strategy

`data/december_chart_inputs.csv` contains only 6 input columns (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`) and omits `market_index`, `quote_signal`, and coordinates. To avoid fabricating missing signals, we validated a dedicated **reduced-feature model** (`Reduced_LightGBM`) trained exclusively on those 6 columns plus OOF city/route residual encodings:
- **Sep–Oct Holdout (`Reduced_LightGBM`)**: MAE = **$122.53**, RMSE = **$638.57**, MAPE = **5.231%**, R2 = **0.8249**
- **Short-Haul Dry Van Subset (`<= 500 mi`)**: MAE = **$52.11**, MAPE = **5.408%**
- **December 2025 Output (`Lexington -> Fort Wayne`, 360 mi, Dry Van, 32,000 lb)**: Predictions range smoothly between **$788.90** and **$807.75** (mean **$798.21**), reflecting genuine mid-week vs weekend freight pricing cycles.

## Reproduction Commands

```powershell
# Run full pipeline (EDA -> CV & Training -> Predictions -> Official Scorer)
python run_pipeline.py

# Or run individual stages
python -m src.explore
python -m src.train
python -m src.predict
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.build_report

# Run automated test suite
pytest tests -v
```

## Output Descriptions

- `validation_predictions.csv`: 12,000 rows (`load_id,predicted_rate`), mean `$2,247.47`, median `$1,938.13`, range `$185.79`–`$6,593.30`.
- `data/december_chart_inputs.csv`: 31 rows preserving all 7 required columns and fixed inputs.
- `scorer_results/candidate_december.png`: Official December 2025 chart generated by `score.py`. *(Note: `score.py` validates prediction file structure, ID completeness, fixed inputs, and positive finite values, and creates the December chart; Spotter evaluates hidden ground-truth accuracy after submission.)*
- `reports/Spotter_Freight_Rate_Prediction_Report.pdf`: Comprehensive technical report.

## Limitations

1. **No Labeled Nov–Dec Data (Holiday Effects Unobservable)**: `train_test.csv` ends on `2025-10-31`, so November–December holiday dynamics (Thanksgiving/Christmas surges) cannot be directly learned from the available historical data.
2. **Reduced-Feature December Uncertainty**: Because `december_chart_inputs.csv` lacks `market_index`, December predictions reflect historical seasonal and weekly cycles rather than spot macro shifts.
3. **Batch Inference Assumption for Missing `market_index`**: Same-date `market_index` imputation assumes batch scoring with same-date peer loads (`validation.csv`); single-row real-time scoring with missing `market_index` would require an external daily `market_index` feed or fall back to the training median.
4. **Impact of Extreme-Residual Loads on Holdout RMSE**: Roughly 1.21% of historical rows exhibit extreme rate-per-mile values (`< $0.80/mi` or `> $5.00/mi`). Because we evaluate on 100% of raw holdout rows without filtering outliers, these extreme-residual records contribute disproportionately to holdout RMSE (`$637.22`) relative to MAE (`$118.52`).

## Conclusion

Through systematic EDA, strict chronological validation, and disciplined feature auditing—most notably excluding `quote_signal` after observing its August degradation and matching Nov–Dec feature diagnostics, and applying `abs(weight)` based on experimental residual evidence—this pipeline delivers accurate, reproducible, and leakage-free freight rate predictions.

---

### Note on GitHub Sharing & Data Privacy

By default, `.gitignore` excludes `original_assessment/`, `data/*.csv`, `validation_predictions.csv`, `submission_bundle/`, and `models/*.joblib` so employer-provided datasets, proprietary assessment PDFs, and large trained model binaries are **not** uploaded publicly. When sharing with the Spotter recruitment team:
- Create a **private GitHub repository** (or follow Spotter's submission instructions) and invite Spotter reviewers as collaborators, or upload `validation_predictions.csv` and `reports/Spotter_Freight_Rate_Prediction_Report.pdf` directly via the Spotter submission form alongside the repository link.
- Confirm with Spotter before making any repository containing proprietary assessment files public.

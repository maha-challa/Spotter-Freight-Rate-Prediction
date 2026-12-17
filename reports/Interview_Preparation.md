# Interview Preparation Guide (Simple English)

This guide explains the entire Spotter Freight Rate Prediction project in plain English so you can explain every design decision confidently in a technical interview.

---

## 1. Complete Project Architecture

Think of the project as a clean 4-stage factory line orchestrated by `run_pipeline.py`:
1. **Explore (`src/explore.py`)**: Audits the CSV files, finds missing values, flags suspected target anomalies, checks date ranges, tests for data leakage, and saves EDA charts in `visualizations/` and stats in `results/`.
2. **Preprocess & Engineer Features (`src/preprocessing.py`, `src/features.py`)**: Normalizes negative weights based on experimental evidence, fills missing values safely without peeking into the future, and creates smart numeric features (like Haversine distance and sine/cosine calendar curves).
3. **Train & Validate (`src/train.py`, `src/evaluate.py`, `src/model_wrapper.py`)**: Splits data strictly by time (past trains the model, future tests it), compares 8 models fairly on the Sep–Oct model comparison and selection holdout, tunes hyperparameters, and saves the winning models in `models/`.
4. **Predict & Score (`src/predict.py`, `score.py`)**: Generates `validation_predictions.csv` (12,000 rows) and fills `data/december_chart_inputs.csv` (31 rows), then runs Spotter's official `score.py` to validate file format and generate `scorer_results/candidate_december.png` (note that `score.py` checks schema/validity and plots the chart rather than measuring hidden accuracy).

---

## 2. Purpose of Every Major File

- `src/config.py`: Stores all file paths, column names, and `RANDOM_SEED = 42` in one place so nothing is hardcoded across scripts.
- `src/explore.py`: Computes summary statistics, KS distribution-shift tests, correlation matrices, and the monthly `quote_signal` check.
- `src/preprocessing.py`: Contains `clean_base_dataframe()`, `identify_extreme_target_outliers()`, and `FreightPreprocessor` (which remembers training medians).
- `src/features.py`: Contains `FreightFeatureBuilder` (supports `"full"` mode for `validation.csv` and `"reduced"` mode for `december_chart_inputs.csv`) and `SmoothedRatePerMileEncoder`.
- `src/model_wrapper.py`: Holds `RatePerMileModelWrapper` (which trains a model to predict `posted_rate / distance` and multiplies back by `distance` at prediction time). Kept in its own file so `joblib` can save and reload models from any script without pickle errors.
- `src/evaluate.py`: Defines the chronological splits, computes MAE/RMSE/MAPE/R-squared, breaks down errors by equipment and distance band, and plots diagnostics.
- `src/train.py`: Runs expanding-window CV, compares all models on Sep–Oct holdout, runs the `quote_signal` ablation test, validates the December model, and saves the final model bundles.
- `src/predict.py`: Loads the saved models, predicts all 12,000 validation rows in exact template order, and fills the 31 December rows while keeping `original_assessment/` untouched.
- `tests/test_pipeline.py`: Automated `pytest` checks that verify data shapes, leakage-free imputation, chronological splitting, and final CSV validity.

---

## 3. How the Model Works (Core Intuition)

If you ask a tree model to predict `posted_rate` directly (from `$57` up to `$25,533`), almost every split focuses on `distance`, and errors on long 2,500-mile trips dominate the training loss.

Instead, we predict **rate per mile** (`posted_rate / distance`), which stays tightly around **$2.15/mile**, and then multiply:
$$\text{Predicted Rate} = \text{Predicted Rate per Mile} \times \text{Distance}$$

**Why Random Forest won (`$118.52` MAE vs `$124.06` for tuned XGBoost):**
- Random Forest builds 150 independent deep trees on bootstrapped samples and averages them.
- In freight data, summer (`market_index` ~1.28–1.30) and autumn (`market_index` ~0.89–0.96) have different market regimes. Sequential boosting models (XGBoost/LightGBM) fit residuals aggressively to summer patterns, whereas bagging (Random Forest) averages out that variance and generalized **$5.54 MAE better** on the Sep–Oct future holdout.

---

## 4. Key Data-Quality Issues & How We Solved Them

1. **The `quote_signal` Trap (Biggest Finding!)**:
   - In Jan, Feb, Mar, Jun, and Sep, `quote_signal` correlates **+0.97 to +0.996** with `rate_per_mile`.
   - In Apr, May, Jul, and Oct, it flips to **-0.98 to -0.994**!
   - In **August 2025**, target correlation drops to **-0.021** (`corr(quote_signal, distance) = +0.013`). Because November–December labels are unavailable in `validation.csv`, we cannot verify its target correlation directly there, but its feature diagnostics (`std = 0.22`, `corr(quote_signal, distance) = 0.017` in Nov and `0.006` in Dec) match August 2025.
   - **Ablation Evidence**: On August 2025 holdout, keeping `quote_signal` worsened MAE from **$86.55 to $154.84**! Dropping it prevents reliance on an unstable feature.
2. **Negative Weights (Experimental Residual Evidence)**:
   - 292 train rows and 145 validation rows had negative weights (e.g., `-47,500`).
   - While we cannot definitively confirm the upstream cause as sign errors, experimental residual testing on positive-weight models showed `abs(weight)` reduced MAE from `$454.10` to `$101.72` (mean residual `-$0.12`). So we apply `abs(weight)` and add a `weight_was_negative` flag.
3. **Missing Values (`weight` and `market_index`)**:
   - Missing `weight` (300 train, 165 val) -> filled with equipment-specific training median.
   - Missing `market_index` (374 train, 249 val) -> because `market_index` is a daily macro index (within-day std is only `0.025`) and shifted from `1.083` (Jan–Oct) to `0.927` (Nov–Dec), filling validation NaNs with the training mean (`1.083`) would add a huge `+0.156` bias. Instead, we fill missing `market_index` from **same-date peer loads** (never using the target!). *Note:* This assumes batch inference with multiple loads per date (true for `validation.csv`); single-row real-time scoring would require an external daily `market_index` feed or fall back to the training median.
4. **Suspected Target Anomalies (~1.21%)**:
   - In `train_test.csv` (48,000 rows), **583 rows** have extreme rate-per-mile values (`266` rows `< $0.80/mi` and `317` rows `> $5.00/mi`, leaving **47,417** eligible rows; note `536` rows lie outside `< $0.80` or `> $6.00/mi`, plus `47` rows between `$5.00` and `$6.00/mi`).
   - We exclude those 583 suspected anomalies only when fitting training folds while **always evaluating on 100% of unfiltered holdout rows**. In `results/outlier_ablation.csv` on Sep–Oct holdout (`n = 9,523`), excluding them improved MAE and MAPE for all three tested models (`Random_Forest` MAE `$118.52` vs `$124.18`, RMSE `$637.22` vs `$636.81`; `LightGBM` MAE `$124.91` vs `$138.72`; `XGBoost_Tuned` config 2 MAE `$122.66` vs `$132.42`, whereas `model_comparison.csv` used CV-selected config 0 with MAE `$124.06`).

---

## 5. Temporal Validation & Data Leakage Prevention

- **Why not random K-Fold?** In random K-Fold, loads from October end up in training while loads from March are in validation—meaning the model sees future `market_index` and seasonal trends. In reality, we predict future months (`Nov–Dec 2025`) from past months (`Jan–Oct 2025`).
- **Our Split**:
  - **Expanding-Window CV** for hyperparameter tuning: Train `Jan–May` -> Val `Jun`; Train `Jan–Jun` -> Val `Jul`; Train `Jan–Jul` -> Val `Aug`.
  - **Model Comparison & Selection Holdout**: Train `Jan–Aug` (38,477 rows) -> Model Comparison & Selection Holdout `Sep–Oct` (9,523 rows).
- **Leakage Prevention Rules**:
  1. Excluded `load_id` (correlates `1.0` with date) and `quote_signal`.
  2. Fit `FreightPreprocessor` and encoders strictly inside each training fold.
  3. Used 5-fold out-of-fold encoding in `SmoothedRatePerMileEncoder` so training rows never encode their own targets.

---

## 6. Evaluation Metrics Explained Simply

- **MAE (Mean Absolute Error — `$118.52`)**: On average, how many dollars off is our prediction? Easy to interpret and less distorted by a few suspected target anomalies.
- **RMSE (Root Mean Squared Error — `$637.22`)**: Squares errors before averaging, so large errors get heavily penalized. Here, ~1.2% extreme-residual holdout loads account for a large share of squared error on raw holdout evaluation.
- **MAPE (Mean Absolute Percentage Error — `5.187%`)**: Average percentage error relative to the actual rate. Guarded against zero/near-zero targets.
- **$R^2$ (`0.8256`)**: Fraction of variance in `posted_rate` explained by the model (`1.0` is perfect).

---

## 7. December Prediction Strategy

`december_chart_inputs.csv` only gives 6 columns (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`)—no `market_index` and no coordinates.
- Instead of guessing or copying `market_index` from `validation.csv` (which would violate "do not fabricate missing information"), we trained a separate **6-feature `Reduced_LightGBM` model** plus out-of-fold city/route residual encodings.
- Evaluated on the Sep–Oct holdout, it scored **$122.53 MAE** overall and **$52.11 MAE (5.41% MAPE)** on short-haul Dry Van loads (`<= 500 mi`).
- For December 1–31 (`Lexington -> Fort Wayne`, 360 mi, Dry Van, 32,000 lb), it predicts smooth weekly cycles between **$788.90 and $807.75** (higher mid-week, lower on weekends).

---

## 8. Common Interview Questions & Simple Answers

1. **Q: Why did you drop `quote_signal` if it had 0.99 correlation in some months?**  
   *A:* Because correlation wasn't stable—it flipped to -0.99 in four months and degraded to `-0.021` in August 2025. While Nov–Dec labels aren't available in `validation.csv` to verify target correlation there, its Nov–Dec feature diagnostics (`corr` with distance near zero) match August, where keeping it nearly doubled MAE (`$154.84` vs `$86.55`).
2. **Q: How did your model handle the 8 unseen cities in `validation.csv`?**  
   *A:* Our primary model (`Random_Forest`) doesn't one-hot encode city names. It uses continuous latitude/longitude, Haversine distance, lane midpoint, and bearing, which generalize naturally to unseen cities.
3. **Q: Why did Random Forest beat XGBoost and LightGBM here?**  
   *A:* Both XGBoost and LightGBM were close (`$124.06` and `$124.91` MAE), but Random Forest's bagging reduced variance across the summer-to-autumn `market_index` shift (`1.28` -> `0.93`), giving `$118.52` MAE and the best RMSE and $R^2$.
4. **Q: Why not filter outliers from your holdout set to make RMSE look better?**  
   *A:* Filtering validation rows would give an artificially optimistic metric. Real evaluation data may contain noise, so we only clean extreme target outliers inside the training fold and always score on 100% of raw holdout rows.
5. **Q: What are the project's limitations and future improvements?**  
   *A:* `train_test.csv` ends October 31, so November–December holiday effects (Thanksgiving/Christmas surges) cannot be directly learned from the available historical data; December inputs lack `market_index`; and same-date `market_index` imputation assumes batch prediction inputs. With 12+ months of historical labels and a live daily market-index lookup, holiday and real-time pricing accuracy would improve further.

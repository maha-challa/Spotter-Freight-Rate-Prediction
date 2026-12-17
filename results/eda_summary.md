# Exploratory Data Analysis (EDA) Summary

## 1. Dataset Dimensions & Date Ranges
- `train_test.csv`: **48,000 rows x 14 columns**, dates **2025-01-01** to **2025-10-31** (304 unique days).
- `validation.csv`: **12,000 rows x 13 columns**, dates **2025-11-01** to **2025-12-31** (61 unique days).
- `december_chart_inputs.csv`: **31 rows x 7 columns** (2025-12-01 to 2025-12-31, Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb).

## 2. Target Variable (`posted_rate`)
- Range: **$57.22** to **$25,533.00**
- Mean: **$2,373.98** | Median: **$2,030.76** | Std: **$1,486.49** | Skewness: **1.9024**
- IQR outliers: **260** rows (high-distance/heavy/reefer loads).

## 3. Leakage & Feature Investigation (`quote_signal`, `market_index`, `load_id`)
- `quote_signal` correlation with `posted_rate`: **-0.0399**
- `quote_signal` correlation with `rate_per_mile` (`posted_rate / distance`): **0.0493**
- `market_index` correlation with `posted_rate`: **0.0342**, with `rate_per_mile`: **0.0835**
- `load_id` correlation with `date`: **1.0**, with `posted_rate`: **0.0246**

See `results/eda_summary.json`, `results/data_quality_issues.csv`, `results/missing_values.csv`, and `results/distribution_shift.csv` for full quantitative details.
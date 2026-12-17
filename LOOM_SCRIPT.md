# Loom Walkthrough Script (2:15 – 2:45 | Camera ON | ~325 Spoken Words)

**Setup Checklist Before Recording:**
- Turn **camera ON** (picture-in-picture bubble in bottom corner).
- Open these tabs/files in order:
  1. `README.md`
  2. `visualizations/eda_quote_signal_regime_shift.png` & `visualizations/eda_temporal_trends.png`
  3. `results/model_comparison.csv` & `visualizations/model_comparison.png`
  4. `src/preprocessing.py`, `src/features.py`, & `src/train.py`
  5. `scorer_results/candidate_december.png` & terminal output from `score.py`

---

### [0:00 – 0:20] Introduction & Objective
**On Screen:** `README.md`  
**Speak:**
> "Hi Spotter team, I'm Challa Mahalakshmi. Today I'm walking through my Freight Rate Prediction solution, built to predict `posted_rate` for the 12,000 loads in `validation.csv` and the 31-day December lane forecast without data leakage."

---

### [0:20 – 0:55] Key EDA & Data-Quality Findings
**On Screen:** `visualizations/eda_quote_signal_regime_shift.png` & `visualizations/eda_temporal_trends.png`  
**Speak:**
> "Exploring the 48,000 training rows from January to October 2025 revealed four key issues. First, `quote_signal` swings between +0.99 and -0.99 correlation across training months before degrading in August. Because November–December labels are unavailable, we can't verify its target correlation there, but its near-zero distance correlation matches August, where keeping it worsened MAE from $86.55 to $154.84—so I excluded `quote_signal` and `load_id`. Second, 437 rows have negative weights; residual testing supported using `abs(weight)`. Third, `market_index` shifted down from 1.08 to 0.93, so I imputed missing values from same-date peers. Fourth, validation adds 8 unseen cities."

---

### [0:55 – 1:30] Validation Split & Chosen Model
**On Screen:** `results/model_comparison.csv` & `visualizations/model_comparison.png`  
**Speak:**
> "Since validation covers future dates, I used chronological splits: expanding-window CV on June through August for tuning, and September through October—9,523 rows—as the model comparison and selection holdout. Predicting `rate_per_mile` times distance stabilized errors across short and long hauls. Out of eight models, Random Forest performed best across every metric—$118.52 MAE, $637.22 RMSE, 5.19% MAPE, and 0.8256 R-squared—nearly halving the $229.10 baseline error."

---

### [1:30 – 2:05] Brief Code Walkthrough
**On Screen:** `src/preprocessing.py`, `src/features.py`, & `src/train.py`  
**Speak:**
> "Quickly walking through `src/`: `preprocessing.py` fits equipment weight medians strictly inside training splits and cleans inputs. `features.py` computes Haversine geometry, equipment interactions, and cyclical calendar features so unseen cities generalize. `train.py` runs temporal CV, evaluates all models on the September–October holdout, and excludes the 1.21%—583 of 48,000 rows—of suspected target anomalies only during training-fold fitting."

---

### [2:05 – 2:35] December Strategy, Scorer Output & Wrap-Up
**On Screen:** `scorer_results/candidate_december.png` & terminal `score.py` output  
**Speak:**
> "For December's 6-column Lexington to Fort Wayne inputs, I validated a separate reduced-feature LightGBM model without fabricating `market_index` or coordinates, achieving $52.11 MAE on short Dry Van loads. In `candidate_december.png`, predictions follow realistic weekly cycles from $788.90 to $807.75. `score.py` verified both output formats and generated the chart, while Spotter evaluates hidden accuracy. Thanks!"

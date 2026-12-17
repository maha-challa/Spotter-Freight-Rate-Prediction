"""Model training, expanding-window temporal tuning, comparison, and artifact persistence."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any, Callable

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TARGET_COL,
    TRAIN_TEST_PATH,
    VISUALIZATIONS_DIR,
)
from src.evaluate import (
    EXPANDING_CV_SPLITS,
    PRIMARY_HOLDOUT_SPLIT,
    TemporalSplit,
    compute_regression_metrics,
    compute_subgroup_metrics,
    generate_evaluation_plots,
    slice_by_split,
)
from src.features import FreightFeatureBuilder
from src.model_wrapper import EquipmentMedianRpmBaseline, RatePerMileModelWrapper
from src.preprocessing import FreightPreprocessor, identify_extreme_target_outliers


def build_candidate_estimators() -> dict[str, Callable[[], Any]]:
    """Return deterministic candidate estimators for comparison."""
    return {
        "Ridge_Regression": lambda: Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))]
        ),
        "Random_Forest": lambda: RandomForestRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=8,
            max_features=0.75,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=1.0,
            random_state=RANDOM_SEED,
        ),
        "XGBoost": lambda: XGBRegressor(
            n_estimators=450,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=10,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            tree_method="hist",
        ),
        "LightGBM": lambda: LGBMRegressor(
            n_estimators=450,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        ),
    }


def tune_gradient_boosters_on_expanding_cv(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Perform focused expanding-window CV hyperparameter tuning on Jan-Aug only."""
    lgb_grid = [
        {"n_estimators": 350, "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 25, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 0.5, "reg_lambda": 2.0},
        {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 35, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.80, "reg_alpha": 1.0, "reg_lambda": 3.0},
        {"n_estimators": 450, "learning_rate": 0.04, "num_leaves": 47, "min_child_samples": 30, "subsample": 0.80, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 1.0, "reg_lambda": 2.0},
        {"n_estimators": 550, "learning_rate": 0.03, "num_leaves": 23, "min_child_samples": 30, "subsample": 0.90, "subsample_freq": 1, "colsample_bytree": 0.85, "reg_alpha": 0.5, "reg_lambda": 1.0},
    ]
    xgb_grid = [
        {"n_estimators": 400, "learning_rate": 0.04, "max_depth": 5, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 15, "reg_alpha": 0.5, "reg_lambda": 2.0},
        {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 6, "subsample": 0.85, "colsample_bytree": 0.80, "min_child_weight": 15, "reg_alpha": 1.0, "reg_lambda": 3.0},
        {"n_estimators": 450, "learning_rate": 0.04, "max_depth": 6, "subsample": 0.80, "colsample_bytree": 0.85, "min_child_weight": 20, "reg_alpha": 0.5, "reg_lambda": 2.0},
    ]

    cv_records: list[dict[str, Any]] = []

    def eval_config(family: str, idx: int, params: dict[str, Any]) -> float:
        maes = []
        for split in EXPANDING_CV_SPLITS:
            tr_f, va_f = slice_by_split(df, split)
            if family == "LightGBM_Tuned":
                est = LGBMRegressor(**params, random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1)
            else:
                est = XGBRegressor(**params, random_state=RANDOM_SEED, n_jobs=-1, tree_method="hist")
            wrapper = RatePerMileModelWrapper(
                estimator=est,
                preprocessor=FreightPreprocessor(),
                feature_builder=FreightFeatureBuilder(mode="full", include_cyclical_year=True, include_target_enc=False),
            )
            wrapper.fit(tr_f, filter_extreme_train_targets=True)
            preds = wrapper.predict(va_f)
            m = compute_regression_metrics(va_f[TARGET_COL].to_numpy(), preds)
            maes.append(m["mae"])
            cv_records.append(
                {
                    "family": family,
                    "config_id": idx,
                    "fold": split.name,
                    "train_rows": len(tr_f),
                    "val_rows": len(va_f),
                    **m,
                    "params": json.dumps(params),
                }
            )
        return float(np.mean(maes))

    best_lgb_score = float("inf")
    best_lgb_params = lgb_grid[0]
    for i, cfg in enumerate(lgb_grid):
        score = eval_config("LightGBM_Tuned", i, cfg)
        if score < best_lgb_score:
            best_lgb_score = score
            best_lgb_params = cfg

    best_xgb_score = float("inf")
    best_xgb_params = xgb_grid[0]
    for i, cfg in enumerate(xgb_grid):
        score = eval_config("XGBoost_Tuned", i, cfg)
        if score < best_xgb_score:
            best_xgb_score = score
            best_xgb_params = cfg

    return best_lgb_params, best_xgb_params, pd.DataFrame(cv_records)


def evaluate_quote_signal_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Quantify the August 2025 quote_signal noise-collapse trap on Fold 3."""
    aug_split = EXPANDING_CV_SPLITS[2]  # Train Jan-Jul, Validate Aug
    tr_df, aug_df = slice_by_split(df, aug_split)
    rows = []
    for use_qs in [False, True]:
        prep = FreightPreprocessor()
        tr_c = prep.fit_transform(tr_df)
        aug_c = prep.transform(aug_df)
        keep = ~identify_extreme_target_outliers(tr_c)
        tr_c = tr_c.loc[keep].copy()

        fb = FreightFeatureBuilder(mode="full", include_cyclical_year=True, include_target_enc=False)
        X_tr = fb.fit_transform(tr_c)
        X_aug = fb.transform(aug_c)
        if use_qs:
            X_tr["quote_signal"] = tr_c["quote_signal"].to_numpy()
            X_aug["quote_signal"] = aug_c["quote_signal"].to_numpy()

        model = LGBMRegressor(
            n_estimators=400, learning_rate=0.04, num_leaves=31,
            min_child_samples=25, random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1,
        )
        model.fit(X_tr, (tr_c[TARGET_COL] / tr_c["distance"]).to_numpy())
        preds = np.clip(model.predict(X_aug) * aug_c["distance"].to_numpy(), 1.0, None)
        m = compute_regression_metrics(aug_c[TARGET_COL].to_numpy(), preds)
        rows.append({"fold": aug_split.name, "include_quote_signal": use_qs, **m})
    return pd.DataFrame(rows)


def extract_feature_importance(estimator: Any, feature_names: list[str]) -> pd.DataFrame | None:
    """Extract feature importances or absolute coefficients if exposed by the estimator."""
    if hasattr(estimator, "feature_importances_"):
        imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "named_steps") and hasattr(estimator.named_steps.get("ridge"), "coef_"):
        imp = np.abs(np.asarray(estimator.named_steps["ridge"].coef_, dtype=float))
    else:
        return None
    return pd.DataFrame({"feature": feature_names, "importance": imp}).sort_values(
        "importance", ascending=False
    )


def run_training_pipeline() -> dict[str, Any]:
    """Execute full temporal CV, holdout comparison, December model validation, and final training."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_TEST_PATH)

    # 1. Expanding-window CV tuning (strictly inside Jan-Aug, before Sep-Oct holdout)
    best_lgb_params, best_xgb_params, cv_df = tune_gradient_boosters_on_expanding_cv(df)
    cv_df.to_csv(RESULTS_DIR / "expanding_cv_results.csv", index=False)

    # 2. Quote-signal ablation proof on August 2025
    qs_ablation_df = evaluate_quote_signal_ablation(df)
    qs_ablation_df.to_csv(RESULTS_DIR / "quote_signal_ablation.csv", index=False)

    # 3. Identical holdout comparison on Sep-Oct 2025
    tr_hold, ho_hold = slice_by_split(df, PRIMARY_HOLDOUT_SPLIT)
    y_tr_all = tr_hold[TARGET_COL].to_numpy()
    y_ho_all = ho_hold[TARGET_COL].to_numpy()

    comparison_rows: list[dict[str, Any]] = []
    holdout_preds_map: dict[str, np.ndarray] = {}
    wrappers_map: dict[str, RatePerMileModelWrapper] = {}

    # Baseline
    t0 = time.perf_counter()
    baseline = EquipmentMedianRpmBaseline().fit(tr_hold)
    t_base = time.perf_counter() - t0
    base_tr_preds = baseline.predict(tr_hold)
    base_ho_preds = baseline.predict(ho_hold)
    m_base_tr = compute_regression_metrics(y_tr_all, base_tr_preds)
    m_base_ho = compute_regression_metrics(y_ho_all, base_ho_preds)
    comparison_rows.append(
        {
            "model": "Baseline_Equip_Median_RPM",
            "train_mae": m_base_tr["mae"],
            "train_rmse": m_base_tr["rmse"],
            "mae": m_base_ho["mae"],
            "rmse": m_base_ho["rmse"],
            "mape_pct": m_base_ho["mape_pct"],
            "r2": m_base_ho["r2"],
            "fit_seconds": round(t_base, 2),
        }
    )
    holdout_preds_map["Baseline_Equip_Median_RPM"] = base_ho_preds

    # Candidate ML models + tuned models
    estimators = build_candidate_estimators()
    estimators["XGBoost_Tuned"] = lambda: XGBRegressor(
        **best_xgb_params, random_state=RANDOM_SEED, n_jobs=-1, tree_method="hist"
    )
    estimators["LightGBM_Tuned"] = lambda: LGBMRegressor(
        **best_lgb_params, random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1
    )

    for model_name, est_fn in estimators.items():
        t0 = time.perf_counter()
        wrapper = RatePerMileModelWrapper(
            estimator=est_fn(),
            preprocessor=FreightPreprocessor(),
            feature_builder=FreightFeatureBuilder(
                mode="full", include_cyclical_year=True, include_target_enc=False
            ),
        )
        wrapper.fit(tr_hold, filter_extreme_train_targets=True)
        fit_secs = time.perf_counter() - t0

        tr_preds = wrapper.predict(tr_hold)
        ho_preds = wrapper.predict(ho_hold)
        m_tr = compute_regression_metrics(y_tr_all, tr_preds)
        m_ho = compute_regression_metrics(y_ho_all, ho_preds)

        comparison_rows.append(
            {
                "model": model_name,
                "train_mae": m_tr["mae"],
                "train_rmse": m_tr["rmse"],
                "mae": m_ho["mae"],
                "rmse": m_ho["rmse"],
                "mape_pct": m_ho["mape_pct"],
                "r2": m_ho["r2"],
                "fit_seconds": round(fit_secs, 2),
            }
        )
        holdout_preds_map[model_name] = ho_preds
        wrappers_map[model_name] = wrapper

    comparison_df = pd.DataFrame(comparison_rows).sort_values("mae").reset_index(drop=True)
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # Select best full-feature model (lowest holdout MAE among ML models)
    best_model_name = str(comparison_df.iloc[0]["model"])
    if best_model_name == "Baseline_Equip_Median_RPM":
        best_model_name = str(comparison_df.iloc[1]["model"])

    best_wrapper_holdout = wrappers_map[best_model_name]
    best_ho_preds = holdout_preds_map[best_model_name]
    subgroup_df = compute_subgroup_metrics(ho_hold, y_ho_all, best_ho_preds)
    subgroup_df.to_csv(RESULTS_DIR / "subgroup_performance.csv", index=False)

    fi_df = extract_feature_importance(
        best_wrapper_holdout.estimator, best_wrapper_holdout.feature_builder.feature_names_
    )
    if fi_df is not None:
        fi_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    generate_evaluation_plots(
        comparison_df=comparison_df,
        holdout_df=ho_hold,
        y_true=y_ho_all,
        y_pred=best_ho_preds,
        best_model_name=best_model_name,
        subgroup_df=subgroup_df,
        feature_importance_df=fi_df,
        out_dir=VISUALIZATIONS_DIR,
    )

    # 4. Validate Reduced-Feature December Model on Sep-Oct holdout (and Dry Van <= 500 mi subset)
    dec_candidates = {
        "Reduced_Ridge": Ridge(alpha=10.0),
        "Reduced_LightGBM": LGBMRegressor(
            **best_lgb_params, random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1
        ),
        "Reduced_XGBoost": XGBRegressor(
            **best_xgb_params, random_state=RANDOM_SEED, n_jobs=-1, tree_method="hist"
        ),
    }
    dec_rows = []
    dec_best_name = "Reduced_LightGBM"
    dec_best_mae = float("inf")
    short_dv_mask = (ho_hold["equipment"].astype(str).str.strip() == "Dry Van") & (
        ho_hold["distance"] <= 500
    )

    for d_name, d_est in dec_candidates.items():
        est_obj = (
            Pipeline([("scaler", StandardScaler()), ("ridge", d_est)])
            if d_name == "Reduced_Ridge"
            else clone(d_est)
        )
        d_wrap = RatePerMileModelWrapper(
            estimator=est_obj,
            preprocessor=FreightPreprocessor(),
            feature_builder=FreightFeatureBuilder(
                mode="reduced", include_cyclical_year=True, include_target_enc=True
            ),
        )
        d_wrap.fit(tr_hold, filter_extreme_train_targets=True)
        d_preds = d_wrap.predict(ho_hold)
        m_all = compute_regression_metrics(y_ho_all, d_preds)
        m_sdv = compute_regression_metrics(
            y_ho_all[short_dv_mask.to_numpy()], d_preds[short_dv_mask.to_numpy()]
        )
        dec_rows.append(
            {
                "model": d_name,
                "holdout_mae": m_all["mae"],
                "holdout_rmse": m_all["rmse"],
                "holdout_mape_pct": m_all["mape_pct"],
                "holdout_r2": m_all["r2"],
                "short_dry_van_mae": m_sdv["mae"],
                "short_dry_van_mape_pct": m_sdv["mape_pct"],
            }
        )
        if m_all["mae"] < dec_best_mae:
            dec_best_mae = m_all["mae"]
            dec_best_name = d_name

    dec_val_df = pd.DataFrame(dec_rows).sort_values("holdout_mae").reset_index(drop=True)
    dec_val_df.to_csv(RESULTS_DIR / "december_model_validation.csv", index=False)

    # 5. Retrain selected final models on 100% of eligible labeled development data (train_test.csv)
    final_full_estimator = estimators[best_model_name]()
    final_full_model = RatePerMileModelWrapper(
        estimator=final_full_estimator,
        preprocessor=FreightPreprocessor(),
        feature_builder=FreightFeatureBuilder(
            mode="full", include_cyclical_year=True, include_target_enc=False
        ),
    )
    final_full_model.fit(df, filter_extreme_train_targets=True)
    joblib.dump(final_full_model, MODELS_DIR / "full_model_bundle.joblib")

    dec_est_factory = {
        "Reduced_Ridge": lambda: Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))]),
        "Reduced_LightGBM": lambda: LGBMRegressor(
            **best_lgb_params, random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1
        ),
        "Reduced_XGBoost": lambda: XGBRegressor(
            **best_xgb_params, random_state=RANDOM_SEED, n_jobs=-1, tree_method="hist"
        ),
    }
    final_dec_model = RatePerMileModelWrapper(
        estimator=dec_est_factory[dec_best_name](),
        preprocessor=FreightPreprocessor(),
        feature_builder=FreightFeatureBuilder(
            mode="reduced", include_cyclical_year=True, include_target_enc=True
        ),
    )
    final_dec_model.fit(df, filter_extreme_train_targets=True)
    joblib.dump(final_dec_model, MODELS_DIR / "december_model_bundle.joblib")

    clean_all_count = int((~identify_extreme_target_outliers(df)).sum())
    training_summary = {
        "total_development_rows": int(len(df)),
        "eligible_clean_target_rows_for_final_fit": clean_all_count,
        "excluded_extreme_corrupted_target_rows": int(len(df) - clean_all_count),
        "primary_holdout_split": {
            "train_range": f"2025-01-01 to {PRIMARY_HOLDOUT_SPLIT.train_end}",
            "train_rows": int(len(tr_hold)),
            "holdout_range": f"{PRIMARY_HOLDOUT_SPLIT.val_start} to {PRIMARY_HOLDOUT_SPLIT.val_end}",
            "holdout_rows": int(len(ho_hold)),
        },
        "best_full_model": best_model_name,
        "best_lgb_params": best_lgb_params,
        "best_xgb_params": best_xgb_params,
        "best_december_model": dec_best_name,
        "holdout_comparison": comparison_df.to_dict(orient="records"),
        "december_model_validation": dec_val_df.to_dict(orient="records"),
        "quote_signal_ablation_aug": qs_ablation_df.to_dict(orient="records"),
    }
    with open(RESULTS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)

    return training_summary


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("Best Full Model:", summary["best_full_model"])
    print("Best December Model:", summary["best_december_model"])
    print(pd.DataFrame(summary["holdout_comparison"]).to_string(index=False))

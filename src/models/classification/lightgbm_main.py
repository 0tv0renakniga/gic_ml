# =========================
# src/models/classification/lightgbm_main.py
# =========================
#!/usr/bin/env python3
"""
* **Description:** Gradient-boosted tree classifier on the engineered feature matrix with validation-driven threshold tuning.
* **Model:** LightGBM Classifier
* `lightgbm`
* `LGBMClassifier`
* imbalance handled with `scale_pos_weight`
* early stopping on validation AUC
* **Model Reasoning:** Strong nonlinear baseline for tabular space-weather features, able to capture threshold effects, interactions, and heterogeneous feature utility across regimes and stations.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* `data/ml/metadata/feature_columns.json` if present
* climatology baseline metrics from:
	* `data/models/climatology/climatology_baseline.json`
* **Expected Output**
* `data/models/lightgbm_main`
* `data/reports/models/lightgbm_main`
* **Evaluation Metric**
* HSS
* ROC AUC
* Brier Skill Score
* Precision/Recall at HSS-optimal threshold
* **Success Criteria**
* Beat logistic regression and persistence on validation HSS
* Provide a strong tabular benchmark before sequence models
* **Script TODO**
* Load ML-ready classification splits
* Build LightGBM-ready matrices with numeric and categorical handling
* Tune a small validation-driven hyperparameter grid
* Sweep decision threshold on validation set
* Save trained model
* Save predictions, feature importances, metrics, and selected threshold
"""

from __future__ import annotations

import argparse
import json
import pickle
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_INPUT_ROOT = Path("data/ml/classification")
DEFAULT_METADATA_ROOT = Path("data/ml/metadata")
DEFAULT_MODEL_DIR = Path("data/models/lightgbm_main")
DEFAULT_REPORT_DIR = Path("data/reports/models/lightgbm_main")

TARGET_COL = "y_event_t_plus_60"
ID_COLS = ["timestamp", "target_time", "station"]
DROP_FEATURE_COLS = {TARGET_COL, "y_gic_proxy_t_plus_60", "forecast_horizon_min", "split"}

# Feature-view definitions (frozen for experiment matrix)
# Curated driver-only: 30 physically motivated columns; no redundant lag/roll variants.
CURATED_DRIVER: list[str] = [
    # L1 solar wind — IMF
    "bz_gsm_nT",
    "bz_gsm_nT_lag30m",
    "bz_gsm_nT_lag60m",
    "bz_gsm_nT_rollmin_60m",
    "bz_south_nT",
    "bt_nT",
    # L1 solar wind — plasma
    "speed_km_s",
    "speed_km_s_lag60m",
    "speed_km_s_rollmean_60m",
    "flow_pressure_nPa",
    "flow_pressure_nPa_lag30m",
    "proton_density_n_cc",
    # Derived coupling functions
    "newell_phi",
    "ey_mV_m",
    # GOES XRS — solar X-ray flux
    "xrs_xrsb_flux",
    "xrs_xrsb_flux_lag60m",
    "xrs_xrsa_flux",
    "xrs_flux_ratio",
    # GOES magnetometer — GEO in-situ
    "gmag_b_gsm_z",
    "gmag_b_gsm_z_lag30m",
    "gmag_b_gsm_x",
    # Swarm LEO — CHAOS residuals (FAC proxy)
    "swarm_residual_total_b_north_nT",
    "swarm_residual_total_b_east_nT",
    # Station geometry
    "mlt_sin",
    "mlt_cos",
    "mlt_hour",
    "doy_sin",
    "doy_cos",
    "sza_deg",
    "glat_deg",
]

# Hybrid extra: 10 curated ground-memory columns.
HYBRID_EXTRA_COLS: list[str] = [
    "abs_dbdt_nt_per_min",
    "abs_dbdt_nt_per_min_lag1m",
    "abs_dbdt_nt_per_min_lag5m",
    "abs_dbdt_nt_per_min_lag10m",
    "abs_dbdt_nt_per_min_lag30m",
    "abs_dbdt_nt_per_min_lag60m",
    "abs_dbdt_nt_per_min_rollmax_5m",
    "abs_dbdt_nt_per_min_rollmax_10m",
    "abs_dbdt_nt_per_min_rollmax_30m",
    "gic_proxy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate main LightGBM classifier."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--metadata-root", type=Path, default=DEFAULT_METADATA_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--include-station",
        action="store_true",
        help="Include station as categorical feature.",
    )
    parser.add_argument(
        "--n-estimators-grid",
        type=int,
        nargs="+",
        default=[500],
    )
    parser.add_argument(
        "--learning-rate-grid",
        type=float,
        nargs="+",
        default=[0.05],
    )
    parser.add_argument(
        "--num-leaves-grid",
        type=int,
        nargs="+",
        default=[63],
    )
    parser.add_argument(
        "--min-child-samples-grid",
        type=int,
        nargs="+",
        default=[100],
    )
    parser.add_argument(
        "--subsample-grid",
        type=float,
        nargs="+",
        default=[0.8],
    )
    parser.add_argument(
        "--colsample-bytree-grid",
        type=float,
        nargs="+",
        default=[0.8],
    )
    parser.add_argument(
        "--threshold-grid-size",
        type=int,
        default=81,
        help="Number of thresholds between 0.10 and 0.90 to test on validation.",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--feature-view",
        choices=["all", "driver_only", "hybrid"],
        default="driver_only",
        help=(
            "Feature view to use. "
            "'driver_only' uses 30 curated physics-motivated columns (no ground history). "
            "'hybrid' adds 10 curated ground-memory columns to driver_only. "
            "'all' uses all 263 columns from feature_columns.json."
        ),
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    return parser.parse_args()


def apply_feature_view(cols: list[str], feature_view: str) -> list[str]:
    """Return the feature columns for the requested view.

    Args:
        cols: Full feature column list from feature_columns.json.
        feature_view: One of 'all', 'driver_only', or 'hybrid'.

    Returns:
        driver_only uses the frozen 30-column curated set;
        hybrid appends 10 curated ground-memory columns; all returns cols as-is.
    """
    if feature_view == "all":
        return cols

    driver_cols = [c for c in CURATED_DRIVER if c in cols]

    if feature_view == "driver_only":
        return driver_cols

    extra = [c for c in HYBRID_EXTRA_COLS if c in cols]
    return driver_cols + extra


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_split(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    return pl.read_parquet(path)

def load_feature_columns(train_df: pl.DataFrame, metadata_root: Path, include_station: bool) -> list[str]:
    feature_json = metadata_root / "feature_columns.json"

    raw_cols = None
    if feature_json.exists():
        payload = json.loads(feature_json.read_text())

        if isinstance(payload, list):
            raw_cols = payload
        elif isinstance(payload, dict):
            for key in ["feature_columns", "features", "columns"]:
                if key in payload and isinstance(payload[key], list):
                    raw_cols = payload[key]
                    break
        else:
            raw_cols = None

    if raw_cols is None:
        raw_cols = [c for c in train_df.columns if c not in DROP_FEATURE_COLS and c not in ID_COLS]

    cols = [c for c in raw_cols if c in train_df.columns]

    if not include_station:
        cols = [c for c in cols if c != "station"]

    leakage_like = [
        c for c in cols
        if ("target" in c.lower()) or ("t_plus" in c.lower()) or ("future" in c.lower())
    ]
    if leakage_like:
        raise ValueError(f"Potential leakage columns detected in feature set: {leakage_like}")

    if not cols:
        fallback_cols = [c for c in train_df.columns if c not in DROP_FEATURE_COLS and c not in ID_COLS]
        if not include_station:
            fallback_cols = [c for c in fallback_cols if c != "station"]
        cols = fallback_cols

    if not cols:
        raise ValueError(
            "No usable feature columns found. "
            f"train_df has {len(train_df.columns)} columns: {train_df.columns}"
        )

    return cols


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def heidke_skill_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    numerator = 2.0 * (tp * tn - fn * fp)
    denominator = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray, climatology_brier: float | None) -> float | None:
    if climatology_brier is None or climatology_brier == 0:
        return None
    bs = float(brier_score_loss(y_true, y_prob))
    return float(1.0 - (bs / climatology_brier))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    climatology_brier: float | None,
) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)

    return {
        "rows": int(len(y_true)),
        "threshold": float(threshold),
        "event_rate_true": float(y_true.mean()) if len(y_true) else None,
        "event_rate_pred": float(y_pred.mean()) if len(y_pred) else None,
        "roc_auc": safe_roc_auc(y_true, y_prob),
        "brier_score": float(brier_score_loss(y_true, y_prob)) if len(y_true) else None,
        "brier_skill_score": brier_skill_score(y_true, y_prob, climatology_brier),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "hss": float(heidke_skill_score(y_true, y_pred)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def select_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    climatology_brier: float | None,
    grid_size: int,
) -> tuple[float, dict]:
    thresholds = np.linspace(0.10, 0.90, grid_size)
    best_threshold = 0.5
    best_metrics = None

    for threshold in thresholds:
        metrics = compute_metrics(y_true, y_prob, float(threshold), climatology_brier)
        if best_metrics is None:
            best_threshold = float(threshold)
            best_metrics = metrics
            continue

        if metrics["hss"] > best_metrics["hss"]:
            best_threshold = float(threshold)
            best_metrics = metrics
        elif metrics["hss"] == best_metrics["hss"]:
            if (metrics["roc_auc"] or -np.inf) > (best_metrics["roc_auc"] or -np.inf):
                best_threshold = float(threshold)
                best_metrics = metrics

    return best_threshold, best_metrics


def load_climatology_briers() -> dict[str, float | None]:
    path = Path("data/models/climatology/climatology_baseline.json")
    if not path.exists():
        return {"val": None, "test": None}
    payload = json.loads(path.read_text())
    return {
        "val": payload.get("brier_reference_val"),
        "test": payload.get("brier_reference_test"),
    }


def save_pickle(path: Path, obj, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    with path.open("wb") as f:
        pickle.dump(obj, f)


def save_json(path: Path, payload: dict, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def prepare_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    categorical_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(X_train[c])]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    if numeric_cols:
        imputer = SimpleImputer(strategy="median")
        X_train[numeric_cols] = imputer.fit_transform(X_train[numeric_cols])
        X_val[numeric_cols] = imputer.transform(X_val[numeric_cols])
        X_test[numeric_cols] = imputer.transform(X_test[numeric_cols])

    for col in categorical_cols:
        X_train[col] = X_train[col].astype("category")
        X_val[col] = pd.Categorical(X_val[col], categories=X_train[col].cat.categories)
        X_test[col] = pd.Categorical(X_test[col], categories=X_train[col].cat.categories)

    return X_train, X_val, X_test, categorical_cols


def main() -> None:
    args = parse_args()

    ensure_dir(args.model_dir)
    ensure_dir(args.report_dir)
    ensure_dir(args.report_dir / "metrics")

    train_df_pl = load_split(args.input_root / "train.parquet")
    val_df_pl = load_split(args.input_root / "val.parquet")
    test_df_pl = load_split(args.input_root / "test.parquet")

    feature_cols = load_feature_columns(train_df_pl, args.metadata_root, args.include_station)
    feature_cols = apply_feature_view(feature_cols, args.feature_view)
    print(f"Feature view: {args.feature_view}  ({len(feature_cols)} features)")

    train_df = train_df_pl.select(ID_COLS + [TARGET_COL] + feature_cols).to_pandas()
    val_df = val_df_pl.select(ID_COLS + [TARGET_COL] + feature_cols).to_pandas()
    test_df = test_df_pl.select(ID_COLS + [TARGET_COL] + feature_cols).to_pandas()

    X_train, X_val, X_test, categorical_cols = prepare_features(train_df, val_df, test_df, feature_cols)
    y_train = train_df[TARGET_COL].astype(int).to_numpy()
    y_val = val_df[TARGET_COL].astype(int).to_numpy()
    y_test = test_df[TARGET_COL].astype(int).to_numpy()

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((1 - y_train).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    climatology_briers = load_climatology_briers()

    best = None
    param_grid = product(
        args.n_estimators_grid,
        args.learning_rate_grid,
        args.num_leaves_grid,
        args.min_child_samples_grid,
        args.subsample_grid,
        args.colsample_bytree_grid,
    )

    for n_estimators, learning_rate, num_leaves, min_child_samples, subsample, colsample_bytree in param_grid:
        model = LGBMClassifier(
            objective="binary",
            boosting_type="gbdt",
            n_estimators=int(n_estimators),
            learning_rate=float(learning_rate),
            num_leaves=int(num_leaves),
            min_child_samples=int(min_child_samples),
            subsample=float(subsample),
            colsample_bytree=float(colsample_bytree),
            scale_pos_weight=float(scale_pos_weight),
            random_state=42,
            n_jobs=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            categorical_feature=categorical_cols if categorical_cols else "auto",
            callbacks=[],
        )

        val_prob = model.predict_proba(X_val)[:, 1]
        best_threshold, val_metrics = select_best_threshold(
            y_val, val_prob, climatology_briers["val"], args.threshold_grid_size
        )

        record = {
            "params": {
                "n_estimators": int(n_estimators),
                "learning_rate": float(learning_rate),
                "num_leaves": int(num_leaves),
                "min_child_samples": int(min_child_samples),
                "subsample": float(subsample),
                "colsample_bytree": float(colsample_bytree),
                "scale_pos_weight": float(scale_pos_weight),
            },
            "model": model,
            "best_threshold": best_threshold,
            "val_metrics": val_metrics,
        }

        if best is None or record["val_metrics"]["hss"] > best["val_metrics"]["hss"]:
            best = record
        elif record["val_metrics"]["hss"] == best["val_metrics"]["hss"]:
            if (record["val_metrics"]["roc_auc"] or -np.inf) > (best["val_metrics"]["roc_auc"] or -np.inf):
                best = record

    best_model = best["model"]
    best_params = best["params"]
    best_threshold = best["best_threshold"]

    val_prob = best_model.predict_proba(X_val)[:, 1]
    test_prob = best_model.predict_proba(X_test)[:, 1]

    val_metrics = compute_metrics(y_val, val_prob, best_threshold, climatology_briers["val"])
    test_metrics = compute_metrics(y_test, test_prob, best_threshold, climatology_briers["test"])

    val_pred = pl.DataFrame(
        {
            "timestamp": val_df["timestamp"],
            "target_time": val_df["target_time"],
            "station": val_df["station"],
            TARGET_COL: y_val,
            "y_prob": val_prob,
            "y_pred": (val_prob >= best_threshold).astype(np.int8),
            "split": ["val"] * len(val_df),
            "model": ["lightgbm_main"] * len(val_df),
        }
    )

    test_pred = pl.DataFrame(
        {
            "timestamp": test_df["timestamp"],
            "target_time": test_df["target_time"],
            "station": test_df["station"],
            TARGET_COL: y_test,
            "y_prob": test_prob,
            "y_pred": (test_prob >= best_threshold).astype(np.int8),
            "split": ["test"] * len(test_df),
            "model": ["lightgbm_main"] * len(test_df),
        }
    )

    model_path = args.model_dir / "model.pkl"
    config_path = args.model_dir / "model_config.json"
    feature_importance_path = args.report_dir / "feature_importance.csv"
    val_pred_path = args.report_dir / "val_predictions.parquet"
    test_pred_path = args.report_dir / "test_predictions.parquet"
    metrics_summary_path = args.report_dir / "metrics" / "metrics_summary.csv"
    metrics_json_path = args.report_dir / "metrics" / "metrics.json"

    existing = [
        p
        for p in [
            model_path,
            config_path,
            feature_importance_path,
            val_pred_path,
            test_pred_path,
            metrics_summary_path,
            metrics_json_path,
        ]
        if p.exists()
    ]
    if existing and not args.force:
        raise FileExistsError(
            "One or more output files already exist. Re-run with --force to overwrite:\n"
            + "\n".join(str(p) for p in existing)
        )

    save_pickle(model_path, best_model, args.force)

    importance_df = pl.DataFrame(
        {
            "feature": feature_cols,
            "importance_gain": best_model.booster_.feature_importance(importance_type="gain"),
            "importance_split": best_model.booster_.feature_importance(importance_type="split"),
        }
    ).sort("importance_gain", descending=True)
    importance_df.write_csv(feature_importance_path)

    val_pred.write_parquet(val_pred_path)
    test_pred.write_parquet(test_pred_path)

    metrics_rows = [
        {"model": "lightgbm_main", "split": "val", **best_params, **val_metrics},
        {"model": "lightgbm_main", "split": "test", **best_params, **test_metrics},
    ]
    pl.DataFrame(metrics_rows).write_csv(metrics_summary_path)

    save_json(
        config_path,
        {
            "model": "lightgbm_main",
            "feature_view": args.feature_view,
            "selected_params": best_params,
            "selected_threshold": best_threshold,
            "categorical_features": categorical_cols,
            "all_feature_columns": feature_cols,
        },
        args.force,
    )

    save_json(
        metrics_json_path,
        {
            "model": "lightgbm_main",
            "selected_params": best_params,
            "selected_threshold": best_threshold,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        args.force,
    )

    print("Done.")
    print(f"Selected params: {best_params}")
    print(f"Selected threshold: {best_threshold:.6f}")
    print(f"Validation HSS: {val_metrics['hss']:.6f}")
    print(f"Test HSS: {test_metrics['hss']:.6f}")


if __name__ == "__main__":
    main()


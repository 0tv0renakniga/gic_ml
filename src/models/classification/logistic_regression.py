# =========================
# src/models/classification/logistic_regression.py
# =========================
#!/usr/bin/env python3
"""
* **Description:** Linear probabilistic classifier on the engineered feature matrix with L2 regularization.
* **Model:** Logistic Regression
* `sklearn`
* `solver='saga'`
* `class_weight='balanced'`
* regularization strength tuned on validation HSS
* **Model Reasoning:** Establishes the linear ceiling and provides an interpretable coefficient-level view of which features contribute.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* `data/ml/metadata/feature_columns.json` if present
* climatology baseline metrics from:
	* `data/models/climatology/climatology_baseline.json`
* **Expected Output**
* `data/models/logistic_regression`
* `data/reports/models/logistic_regression`
* **Evaluation Metric**
* HSS
* ROC AUC
* Brier Skill Score
* Precision/Recall at HSS-optimal threshold
* **Success Criteria**
* Outperform persistence
* Provide a stable linear comparison point for LightGBM and LSTM
* **Script TODO**
* Load ML-ready classification splits
* Build preprocessing pipeline:
	* median imputation if needed
	* scaling
	* optional station one-hot encoding if station is retained as a categorical feature
* Tune regularization strength on validation HSS
* Sweep decision threshold on validation set
* Save trained model
* Save predictions, coefficients, metrics, and selected threshold
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_INPUT_ROOT = Path("data/ml/classification")
DEFAULT_METADATA_ROOT = Path("data/ml/metadata")
DEFAULT_MODEL_DIR = Path("data/models/logistic_regression")
DEFAULT_REPORT_DIR = Path("data/reports/models/logistic_regression")

TARGET_COL = "y_event_t_plus_60"
ID_COLS = ["timestamp", "target_time", "station"]
DROP_FEATURE_COLS = {TARGET_COL, "y_gic_proxy_t_plus_60", "forecast_horizon_min", "split"}

# Feature-view definitions (frozen for experiment matrix)
# Curated driver-only: 30 physically motivated columns; no redundant lag/roll variants.
# Selection rationale: one representative lag per physical family at the key
# propagation timescales (30 min, 60 min). Eliminates 178 redundant lag/roll
# columns that caused OOM at 208 cols × 13M rows.
CURATED_DRIVER: list[str] = [
    # L1 solar wind — IMF
    "bz_gsm_nT",               # primary coupling driver
    "bz_gsm_nT_lag30m",        # 30-min memory
    "bz_gsm_nT_lag60m",        # 60-min memory
    "bz_gsm_nT_rollmin_60m",   # worst southward in past hour
    "bz_south_nT",             # rectified southward component
    "bt_nT",                   # total IMF magnitude
    # L1 solar wind — plasma
    "speed_km_s",
    "speed_km_s_lag60m",
    "speed_km_s_rollmean_60m",
    "flow_pressure_nPa",
    "flow_pressure_nPa_lag30m",
    "proton_density_n_cc",
    # Derived coupling functions
    "newell_phi",              # V^(4/3) Bt^(2/3) sin^(8/3)(theta/2)
    "ey_mV_m",                 # interplanetary electric field proxy
    # GOES XRS — solar X-ray flux
    "xrs_xrsb_flux",           # 1-8 Å soft X-ray
    "xrs_xrsb_flux_lag60m",
    "xrs_xrsa_flux",           # 0.5-4 Å hard X-ray
    "xrs_flux_ratio",          # spectral hardness
    # GOES magnetometer — GEO in-situ
    "gmag_b_gsm_z",            # Bz in GSM (tail stretching)
    "gmag_b_gsm_z_lag30m",
    "gmag_b_gsm_x",            # Bx in GSM (equatorial current sheet)
    # Swarm LEO — CHAOS-model residuals (FAC proxy)
    "swarm_residual_total_b_north_nT",
    "swarm_residual_total_b_east_nT",
    # Station geometry
    "mlt_sin",                 # magnetic local time (cyclic encoding)
    "mlt_cos",
    "mlt_hour",                # raw MLT (tree splits)
    "doy_sin",                 # day-of-year seasonality
    "doy_cos",
    "sza_deg",                 # solar zenith angle
    "glat_deg",                # geographic latitude
]

# Hybrid extra: 10 curated short-window ground-memory columns added on top of
# CURATED_DRIVER. Window capped at 60 min — strictly shorter than the 60-min
# forecast horizon, ensuring no leakage.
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
        description="Train and evaluate leakage-safe logistic regression classifier."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--metadata-root", type=Path, default=DEFAULT_METADATA_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 1.0, 3.0, 10.0],
        help="Inverse regularization strengths to test.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=2000,
        help="Maximum iterations for solver convergence.",
    )
    parser.add_argument(
        "--include-station",
        action="store_true",
        help="Include station as a one-hot categorical feature.",
    )
    parser.add_argument(
        "--threshold-grid-size",
        type=int,
        default=81,
        help="Number of thresholds between 0.10 and 0.90 to test on validation.",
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
    parser.add_argument(
        "--train-sample-n",
        type=int,
        default=2_000_000,
        help=(
            "Max training rows to use (stratified by label). "
            "Prevents OOM on large datasets. Set to 0 to use all rows."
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
        Filtered list: driver_only uses the frozen 30-column curated set;
        hybrid appends 10 curated ground-memory columns; all returns cols as-is.
    """
    if feature_view == "all":
        return cols

    # driver_only: explicit curated set (intersected with available cols)
    driver_cols = [c for c in CURATED_DRIVER if c in cols]

    if feature_view == "driver_only":
        return driver_cols

    # hybrid: curated driver + curated ground-memory extras
    extra = [c for c in HYBRID_EXTRA_COLS if c in cols]
    return driver_cols + extra


def stratified_sample_train(
    df: pd.DataFrame, target_col: str, n: int, random_state: int = 42
) -> pd.DataFrame:
    """Return a stratified subsample of the training DataFrame.

    Samples proportionally from positive and negative classes to preserve
    the class ratio. Safe when n >= number of rows (returns full df).

    Args:
        df: Full training DataFrame.
        target_col: Binary label column name.
        n: Maximum number of rows to sample.
        random_state: Random seed for reproducibility.

    Returns:
        Subsampled DataFrame with the same class ratio as the input.
    """
    if n <= 0 or n >= len(df):
        return df

    pos = df[df[target_col] == 1]
    neg = df[df[target_col] == 0]
    rate = pos.shape[0] / len(df)
    n_pos = min(int(n * rate), len(pos))
    n_neg = min(n - n_pos, len(neg))

    sampled_pos = pos.sample(n=n_pos, random_state=random_state)
    sampled_neg = neg.sample(n=n_neg, random_state=random_state)
    return pd.concat([sampled_pos, sampled_neg]).sample(frac=1, random_state=random_state).reset_index(drop=True)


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
            raw_cols = payload.get("feature_columns")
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
        raise ValueError(
            "No usable feature columns found after intersecting metadata with train parquet columns."
        )

    return cols


def split_feature_types(df: pd.DataFrame, feature_cols: list[str]) -> tuple[list[str], list[str]]:
    numeric_cols = []
    categorical_cols = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def build_pipeline(numeric_cols: list[str], categorical_cols: list[str], c_value: float, max_iter: int) -> Pipeline:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )

    model = LogisticRegression(
        penalty="l2",
        C=c_value,
        solver="saga",
        class_weight="balanced",
        max_iter=max_iter,
        n_jobs=1,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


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


def load_climatology_briers(model_root: Path) -> dict[str, float | None]:
    path = Path("data/models/climatology/climatology_baseline.json")
    if not path.exists():
        return {"val": None, "test": None}
    payload = json.loads(path.read_text())
    return {
        "val": payload.get("brier_reference_val"),
        "test": payload.get("brier_reference_test"),
    }


def get_feature_names(fitted_pipeline: Pipeline, numeric_cols: list[str], categorical_cols: list[str]) -> list[str]:
    preprocessor: ColumnTransformer = fitted_pipeline.named_steps["preprocessor"]
    feature_names = []

    if numeric_cols:
        feature_names.extend(numeric_cols)

    if categorical_cols:
        onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_names = list(onehot.get_feature_names_out(categorical_cols))
        feature_names.extend(cat_names)

    return feature_names


def save_pickle(path: Path, obj, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    with path.open("wb") as f:
        pickle.dump(obj, f)


def save_json(path: Path, payload: dict, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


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
    val_df   = val_df_pl.select(ID_COLS + [TARGET_COL] + feature_cols).to_pandas()
    test_df  = test_df_pl.select(ID_COLS + [TARGET_COL] + feature_cols).to_pandas()

    if args.train_sample_n > 0 and args.train_sample_n < len(train_df):
        original_n = len(train_df)
        train_df = stratified_sample_train(train_df, TARGET_COL, args.train_sample_n)
        print(f"Training subsample: {len(train_df):,} / {original_n:,} rows (stratified)")

    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    y_train = train_df[TARGET_COL].astype(int).to_numpy()
    y_val = val_df[TARGET_COL].astype(int).to_numpy()
    y_test = test_df[TARGET_COL].astype(int).to_numpy()

    numeric_cols, categorical_cols = split_feature_types(X_train, feature_cols)
    climatology_briers = load_climatology_briers(args.model_dir)

    best = None

    for c_value in args.c_grid:
        pipeline = build_pipeline(numeric_cols, categorical_cols, float(c_value), args.max_iter)
        pipeline.fit(X_train, y_train)

        val_prob = pipeline.predict_proba(X_val)[:, 1]
        best_threshold, val_metrics = select_best_threshold(
            y_val, val_prob, climatology_briers["val"], args.threshold_grid_size
        )

        record = {
            "C": float(c_value),
            "pipeline": pipeline,
            "val_prob": val_prob,
            "best_threshold": best_threshold,
            "val_metrics": val_metrics,
        }

        if best is None or record["val_metrics"]["hss"] > best["val_metrics"]["hss"]:
            best = record
        elif record["val_metrics"]["hss"] == best["val_metrics"]["hss"]:
            if (record["val_metrics"]["roc_auc"] or -np.inf) > (best["val_metrics"]["roc_auc"] or -np.inf):
                best = record

    best_pipeline = best["pipeline"]
    best_C = best["C"]
    best_threshold = best["best_threshold"]

    val_prob = best_pipeline.predict_proba(X_val)[:, 1]
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]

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
            "model": ["logistic_regression"] * len(val_df),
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
            "model": ["logistic_regression"] * len(test_df),
        }
    )

    model_path = args.model_dir / "model.pkl"
    config_path = args.model_dir / "model_config.json"
    coeffs_path = args.report_dir / "coefficients.csv"
    val_pred_path = args.report_dir / "val_predictions.parquet"
    test_pred_path = args.report_dir / "test_predictions.parquet"
    metrics_summary_path = args.report_dir / "metrics" / "metrics_summary.csv"
    metrics_json_path = args.report_dir / "metrics" / "metrics.json"

    existing = [
        p
        for p in [
            model_path,
            config_path,
            coeffs_path,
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

    save_pickle(model_path, best_pipeline, args.force)

    feature_names = get_feature_names(best_pipeline, numeric_cols, categorical_cols)
    coefficients = best_pipeline.named_steps["model"].coef_[0]
    coef_df = pl.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "abs_coefficient": np.abs(coefficients),
        }
    ).sort("abs_coefficient", descending=True)
    coef_df.write_csv(coeffs_path)

    val_pred.write_parquet(val_pred_path)
    test_pred.write_parquet(test_pred_path)

    metrics_rows = [
        {"model": "logistic_regression", "split": "val", "C": best_C, **val_metrics},
        {"model": "logistic_regression", "split": "test", "C": best_C, **test_metrics},
    ]
    pl.DataFrame(metrics_rows).write_csv(metrics_summary_path)

    save_json(
        config_path,
        {
            "model": "logistic_regression",
            "solver": "saga",
            "penalty": "l2",
            "class_weight": "balanced",
            "feature_view": args.feature_view,
            "selected_C": best_C,
            "selected_threshold": best_threshold,
            "numeric_features": numeric_cols,
            "categorical_features": categorical_cols,
            "all_feature_columns": feature_cols,
        },
        args.force,
    )

    save_json(
        metrics_json_path,
        {
            "model": "logistic_regression",
            "selected_C": best_C,
            "selected_threshold": best_threshold,
            "val_metrics": {"C": best_C, **val_metrics},
            "test_metrics": {"C": best_C, **test_metrics},
        },
        args.force,
    )

    print("Done.")
    print(f"Selected C: {best_C:.6f}")
    print(f"Selected threshold: {best_threshold:.6f}")
    print(f"Validation HSS: {val_metrics['hss']:.6f}")
    print(f"Test HSS: {test_metrics['hss']:.6f}")


if __name__ == "__main__":
    main()


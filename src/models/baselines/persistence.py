#!/usr/bin/env python3
"""
* **Description:** Predict the future event label at t+60 using a persistence rule based on the current-time event state available at forecast issue time.
* **Model:** Persistence baseline
* rule-based baseline
* no learned parameters
* **Model Reasoning:** Persistence is a standard forecasting reference that assumes the near-future state remains the same as the present state. It is the operational must-beat baseline for short-horizon event prediction. 
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* current-time proxy columns from the engineered feature set, preferring:
	* `gic_proxy`
	* otherwise `abs_dbdt_nt_per_min`
	* otherwise `dbht_mag`
* **Expected Output**
* `data/models/persistence`
* `data/reports/models/persistence`
* **Evaluation Metric**
* HSS
* ROC AUC if a probabilistic score proxy is defined
* Brier Score
* Precision/Recall at the fixed persistence threshold
* **Success Criteria**
* Establish the must-beat operational baseline for learned classifiers
* Provide a transparent benchmark stronger than climatology for short-horizon forecasting
* **Script TODO**
* Load ML-ready classification splits
* Identify an allowed current-time disturbance proxy available at issue time
* Convert the proxy into a persistence event forecast using a documented threshold
* Emit deterministic predictions and a simple probability proxy
* Save trained-baseline metadata, predictions, and metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_INPUT_ROOT = Path("data/ml/classification")
DEFAULT_MODEL_DIR = Path("data/models/persistence")
DEFAULT_REPORT_DIR = Path("data/reports/models/persistence")

TARGET_COL = "y_event_t_plus_60"
ID_COLS = ["timestamp", "target_time", "station"]

DEFAULT_PROXY_CANDIDATES = [
    "gic_proxy",
    "abs_dbdt_nt_per_min",
    "dbht_mag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Persistence baseline for one-hour-ahead event classification."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--proxy-col",
        type=str,
        default=None,
        help="Optional explicit current-time proxy column to use for persistence.",
    )
    parser.add_argument(
        "--event-threshold",
        type=float,
        default=2.0,
        help="Threshold applied to the current-time proxy to create the persistence event forecast.",
    )
    parser.add_argument(
        "--probability-mode",
        choices=["binary", "scaled"],
        default="binary",
        help="How to emit probability-like scores: binary uses {0,1}; scaled clips proxy/threshold to [0,1].",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_split(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    df = pl.read_parquet(path)

    required = set(ID_COLS + [TARGET_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    return df


def choose_proxy_column(df: pl.DataFrame, explicit_proxy: str | None) -> str:
    cols = set(df.columns)

    if explicit_proxy is not None:
        if explicit_proxy not in cols:
            raise ValueError(f"Requested proxy column not found: {explicit_proxy}")
        return explicit_proxy

    for candidate in DEFAULT_PROXY_CANDIDATES:
        if candidate in cols:
            return candidate

    raise ValueError(
        "No persistence proxy column found. Tried: "
        + ", ".join(DEFAULT_PROXY_CANDIDATES)
        + ". Pass --proxy-col explicitly if needed."
    )


def heidke_skill_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    numerator = 2.0 * (tp * tn - fn * fp)
    denominator = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def make_probability_proxy(proxy_values: np.ndarray, threshold: float, mode: str) -> np.ndarray:
    if mode == "binary":
        return (proxy_values >= threshold).astype(np.float64)

    scaled = proxy_values / threshold
    scaled = np.clip(scaled, 0.0, 1.0)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)
    return scaled.astype(np.float64)


def evaluate_predictions(
    df: pl.DataFrame,
    *,
    split_name: str,
    proxy_col: str,
    event_threshold: float,
    probability_mode: str,
) -> tuple[pl.DataFrame, dict]:
    y_true = df[TARGET_COL].cast(pl.Int8).to_numpy()
    proxy = df[proxy_col].cast(pl.Float64).fill_null(0.0).to_numpy()

    y_pred = (proxy >= event_threshold).astype(np.int8)
    y_prob = make_probability_proxy(proxy, event_threshold, probability_mode)

    pred_df = df.select(ID_COLS + [TARGET_COL]).with_columns(
        [
            pl.Series("persistence_proxy_value", proxy),
            pl.Series("y_prob", y_prob),
            pl.Series("y_pred", y_pred),
            pl.lit(split_name).alias("split"),
            pl.lit("persistence").alias("model"),
            pl.lit(proxy_col).alias("proxy_col"),
            pl.lit(event_threshold).alias("proxy_threshold"),
        ]
    )

    metrics = {
        "model": "persistence",
        "split": split_name,
        "rows": int(len(df)),
        "proxy_col": proxy_col,
        "proxy_threshold": float(event_threshold),
        "probability_mode": probability_mode,
        "event_rate_true": float(y_true.mean()) if len(y_true) else None,
        "event_rate_pred": float(y_pred.mean()) if len(y_pred) else None,
        "brier_score": float(brier_score_loss(y_true, y_prob)) if len(y_true) else None,
        "roc_auc": safe_roc_auc(y_true, y_prob),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)) if len(y_true) else None,
        "recall": float(recall_score(y_true, y_pred, zero_division=0)) if len(y_true) else None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) if len(y_true) else None,
        "hss": float(heidke_skill_score(y_true, y_pred)) if len(y_true) else None,
    }
    return pred_df, metrics


def save_json(path: Path, payload: dict, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()

    ensure_dir(args.model_dir)
    ensure_dir(args.report_dir)
    ensure_dir(args.report_dir / "metrics")

    train_df = load_split(args.input_root / "train.parquet")
    val_df = load_split(args.input_root / "val.parquet")
    test_df = load_split(args.input_root / "test.parquet")

    proxy_col = choose_proxy_column(train_df, args.proxy_col)

    val_pred_df, val_metrics = evaluate_predictions(
        val_df,
        split_name="val",
        proxy_col=proxy_col,
        event_threshold=args.event_threshold,
        probability_mode=args.probability_mode,
    )
    test_pred_df, test_metrics = evaluate_predictions(
        test_df,
        split_name="test",
        proxy_col=proxy_col,
        event_threshold=args.event_threshold,
        probability_mode=args.probability_mode,
    )

    val_pred_path = args.report_dir / "val_predictions.parquet"
    test_pred_path = args.report_dir / "test_predictions.parquet"
    metrics_json_path = args.report_dir / "metrics" / "metrics.json"
    summary_csv_path = args.report_dir / "metrics" / "metrics_summary.csv"
    model_json_path = args.model_dir / "persistence_config.json"

    existing = [
        p for p in [val_pred_path, test_pred_path, metrics_json_path, summary_csv_path, model_json_path] if p.exists()
    ]
    if existing and not args.force:
        raise FileExistsError(
            "One or more output files already exist. Re-run with --force to overwrite:\n"
            + "\n".join(str(p) for p in existing)
        )

    val_pred_df.write_parquet(val_pred_path)
    test_pred_df.write_parquet(test_pred_path)

    metrics_rows = [val_metrics, test_metrics]
    pl.DataFrame(metrics_rows).write_csv(summary_csv_path)

    save_json(
        metrics_json_path,
        {
            "model": "persistence",
            "proxy_col": proxy_col,
            "proxy_threshold": args.event_threshold,
            "probability_mode": args.probability_mode,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        force=args.force,
    )

    save_json(
        model_json_path,
        {
            "model": "persistence",
            "proxy_col": proxy_col,
            "proxy_threshold": args.event_threshold,
            "probability_mode": args.probability_mode,
            "input_root": str(args.input_root),
            "report_dir": str(args.report_dir),
        },
        force=args.force,
    )

    print("Done.")
    print(f"Persistence proxy column: {proxy_col}")
    print(f"Proxy threshold: {args.event_threshold:.6f}")
    print(f"Probability mode: {args.probability_mode}")
    print(f"Validation predictions: {val_pred_path}")
    print(f"Test predictions: {test_pred_path}")
    print(f"Metrics summary: {summary_csv_path}")
    print(f"Model config: {model_json_path}")


if __name__ == "__main__":
    main()


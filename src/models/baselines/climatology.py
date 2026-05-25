#!/usr/bin/env python3
"""
* **Description:** Predict a constant event probability equal to the training-period event rate for all validation and test rows.
* **Model:** Climatology baseline
* probabilistic constant baseline
* no learned parameters beyond training base rate
* **Model Reasoning:** Required reference model for Brier Skill Score because BSS is defined relative to climatology. Also provides a calibration floor for probabilistic forecasts.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* **Expected Output**
* `data/models/climatology`
* `data/reports/models/climatology`
* **Evaluation Metric**
* Brier Score
* Brier Skill Score reference
* ROC AUC, expected near 0.5 for constant score handling
* Precision/Recall only as a diagnostic if thresholded
* **Success Criteria**
* Serve as the denominator/reference for Brier Skill Score
* Provide a simple probabilistic floor that all trained classifiers should improve on
* **Script TODO**
* Load ML-ready classification train/val/test splits
* Compute training-set base event rate only from the train split
* Predict constant probability for validation and test rows
* Optionally derive a constant class prediction using a documented threshold
* Save predictions and metrics
* Export climatology Brier Score and base rate for downstream comparison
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
DEFAULT_MODEL_DIR = Path("data/models/climatology")
DEFAULT_REPORT_DIR = Path("data/reports/models/climatology")
TARGET_COL = "y_event_t_plus_60"
ID_COLS = ["timestamp", "target_time", "station"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Climatology baseline for one-hour-ahead event classification."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold used to convert constant probabilities into class predictions.",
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


def heidke_skill_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    numerator = 2.0 * (tp * tn - fn * fp)
    denominator = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def evaluate_predictions(df: pl.DataFrame, threshold: float, split_name: str, base_rate: float) -> tuple[pl.DataFrame, dict]:
    y_true = df[TARGET_COL].cast(pl.Int8).to_numpy()
    y_prob = np.full(shape=len(df), fill_value=base_rate, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int8)

    pred_df = df.select(ID_COLS + [TARGET_COL]).with_columns(
        [
            pl.Series("y_prob", y_prob),
            pl.Series("y_pred", y_pred),
            pl.lit(split_name).alias("split"),
            pl.lit("climatology").alias("model"),
        ]
    )

    metrics = {
        "model": "climatology",
        "split": split_name,
        "rows": int(len(df)),
        "base_rate_train": float(base_rate),
        "threshold": float(threshold),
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

    y_train = train_df[TARGET_COL].cast(pl.Int8).to_numpy()
    if len(y_train) == 0:
        raise ValueError("Training split is empty.")
    base_rate = float(y_train.mean())

    val_pred_df, val_metrics = evaluate_predictions(val_df, args.threshold, "val", base_rate)
    test_pred_df, test_metrics = evaluate_predictions(test_df, args.threshold, "test", base_rate)

    val_pred_path = args.report_dir / "val_predictions.parquet"
    test_pred_path = args.report_dir / "test_predictions.parquet"
    metrics_json_path = args.report_dir / "metrics" / "metrics.json"
    summary_csv_path = args.report_dir / "metrics" / "metrics_summary.csv"
    baseline_json_path = args.model_dir / "climatology_baseline.json"

    if (val_pred_path.exists() or test_pred_path.exists() or metrics_json_path.exists() or baseline_json_path.exists()) and not args.force:
        raise FileExistsError("One or more output files already exist. Re-run with --force to overwrite.")

    val_pred_df.write_parquet(val_pred_path)
    test_pred_df.write_parquet(test_pred_path)

    metrics_rows = [val_metrics, test_metrics]
    pl.DataFrame(metrics_rows).write_csv(summary_csv_path)

    save_json(
        metrics_json_path,
        {
            "model": "climatology",
            "train_base_rate": base_rate,
            "threshold": args.threshold,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        force=True,
    )

    save_json(
        baseline_json_path,
        {
            "model": "climatology",
            "train_base_rate": base_rate,
            "brier_reference_val": val_metrics["brier_score"],
            "brier_reference_test": test_metrics["brier_score"],
            "threshold": args.threshold,
        },
        force=args.force,
    )

    print("Done.")
    print(f"Train base rate: {base_rate:.6f}")
    print(f"Validation predictions: {val_pred_path}")
    print(f"Test predictions: {test_pred_path}")
    print(f"Metrics summary: {summary_csv_path}")
    print(f"Baseline reference: {baseline_json_path}")


if __name__ == "__main__":
    main()

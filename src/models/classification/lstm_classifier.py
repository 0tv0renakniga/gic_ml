#!/usr/bin/env python3
"""
Train compact PyTorch LSTM classifiers using a memory-efficient lazy-window pipeline.

Purpose
-------
This script trains and evaluates binary LSTM classifiers for the six canonical
station-level warning targets while avoiding the main memory failure mode of
naively materializing every overlapping sequence window in RAM.

Instead of prebuilding dense sequence tensors like:

    X_train_seq.shape = (n_sequences, lookback_steps, n_features)

the script:
- loads row-wise train/val/test tables,
- fits preprocessing on training rows only,
- scales rows once per split,
- stores row-wise scaled arrays,
- builds only valid sequence endpoint indices per station and split,
- constructs sequence windows lazily inside a Dataset.

This design is much more memory-efficient for heavily overlapping windows.

Targets
-------
    - target_geq_p95_30m
    - target_geq_p99_30m
    - target_geq_p95_60m
    - target_geq_p99_60m
    - target_geq_p95_120m
    - target_geq_p99_120m

Core design decisions
---------------------
- One LSTM per target.
- One split-specific row matrix per target: train, val, test.
- No sequence crosses a station boundary.
- No sequence crosses a split boundary.
- Imputer and scaler are fit on training rows only.
- Validation selects the classification threshold by F2 by default.
- Prediction outputs match the evaluator schema used by the rest of the project.
- DataLoader uses `num_workers=0` by default to avoid memory replication.
- CPU thread controls are exposed to better use available cores without spawning
  many data-loading worker processes.

Expected input layout
---------------------
data/ml/standardized/
    metadata/
        feature_columns.json
    target_geq_p95_30m/
        train.parquet
        val.parquet
        test.parquet
    ...
    target_geq_p99_120m/
        train.parquet
        val.parquet
        test.parquet

Output layout
-------------
data/reports/models/lstm_classifier/
    summary_metrics.csv
    run_config.json
    target_geq_p95_30m/
        artifacts/
            model.pt
            model_config.json
        metrics/
            training_history.csv
            validation_threshold_grid.csv
            metrics_summary.csv
        predictions/
            train_predictions.parquet
            val_predictions.parquet
            test_predictions.parquet
    ...

Why this version
----------------
The earlier eager-window version can spill into swap because overlapping time
windows multiply the effective dataset size in memory. This version avoids that
by storing only row-wise arrays and endpoint indices, then slicing windows on
demand in `__getitem__`.

Notes
-----
- `BCEWithLogitsLoss` is used with `pos_weight` for class imbalance handling.
- `batch_first=True` means input tensors follow:
      (batch, seq_len, features)
- Keep the first benchmark small and stable; do not start by scaling up hidden
  size, sequence length, or DataLoader workers.

Notes: Future
-------------
Current: keep the LSTM benchmark simple and do not expand the
architecture search before freezing results. A nonlinear classification head
(e.g. LSTM final hidden state -> small MLP -> logit) is a reasonable future
ablation, but it is unlikely to be the primary cause of underperformance by
itself. More likely drivers are training-set size, rare-event imbalance,
sequence representation limits, and general task-model mismatch relative to
strong tabular methods like LightGBM.

Potential follow-up: test a curated event-focused training set for the LSTM,
especially for rare p99 targets. A practical starting point is to build
training-centered windows around published substorm onset times from Chen
(2025), while keeping validation and test splits unchanged so evaluation
remains comparable to the main benchmark.

Candidate onset times:
[
    "2011-08-05 18:02", "2015-02-16 19:24", "2015-03-17 04:07",
    "2015-04-09 21:52", "2015-04-14 12:55", "2015-05-12 18:05",
    "2015-05-18 10:12", "2015-06-07 10:30", "2015-06-22 05:00",
    "2015-07-04 13:06", "2015-07-10 22:21", "2015-07-23 01:51",
    "2015-08-15 08:04", "2015-08-26 05:45", "2015-09-07 13:13",
    "2015-09-08 21:45", "2015-09-20 05:46", "2015-10-04 00:30",
    "2015-10-07 01:41", "2015-11-03 05:31", "2015-11-06 18:09",
    "2015-11-30 06:09", "2015-12-19 16:13", "2024-05-10 18:00"
]

Important: curated-event training should be treated as an ablation or future
work unless it is fully implemented, documented, and evaluated under the same
leakage-safe protocol as the main benchmark.

New information bottleneck principle and physics-informed modeling:
--layer-sizes 24,16,8,4
For paper:
Good question to pressure-test before writing it up.

---

**What you're doing**

Each LSTM layer in your stack processes the sequence and passes a compressed representation to the next layer. By making each layer narrower, you're forcing the network to discard information at each stage — just like the physical system does.

```
Solar wind (L1)     →  32 hidden  — raw, noisy, high-dimensional signal
Magnetosphere (GEO) →  24 hidden  — compressed by Earth's magnetic field
Ionosphere (LEO)    →  16 hidden  — further filtered, orbital averaging
Ground GIC          →   4 hidden  — sparse, local station response
```

---

**The motivation — three separate ideas support this:**

**1. Information bottleneck theory** (Tishby et al., 2000; Tishby & Schwartz-Ziv, 2017)
The best neural networks learn to compress input information down to only what's relevant for the target. A narrowing architecture *enforces* this compression structurally rather than hoping the optimizer discovers it. Each layer can only pass forward what fits through the bottleneck — irrelevant variance gets discarded.

**2. Hierarchical feature learning in deep networks** (Bengio et al., 2013 — *Representation Learning: A Review*)
Deep networks naturally learn increasingly abstract representations at each layer. Your narrowing matches the physics: L1 features (solar wind speed, Bz) are raw measurements; by the time you reach ground GIC the relevant signal is a highly compressed summary of the upstream chain. Uniform hidden size treats all layers as equally expressive — your architecture says later layers *should* be less expressive because the physical signal is more filtered.

**3. Physics-informed neural networks (PINNs)** (Raissi et al., 2019 — *Journal of Computational Physics*)
The core PINN idea is encoding known physical structure into the network architecture rather than learning it from scratch. You're not using the full PINN framework (no differential equations in the loss), but you're applying the same principle: the Sun→L1→GEO→LEO→Ground causal chain is known physics, so you embed it structurally rather than hoping the data alone teaches it.

---

**Where it's weaker — be honest about this:**

- The specific numbers `32,24,16,8` are not derived from physics — they're reasonable guesses. You'd need ablation experiments to justify those exact values.
- Standard `nn.LSTM` with `num_layers=4` already learns inter-layer compression implicitly. Your architecture *constrains* it — that's only better if the constraint matches reality.
- There's no direct prior work doing exactly this for the Sun-to-ground GIC chain, which means you can't cite a paper that validates your specific setup — only the general principles above.

---

**How to frame it in writing:**

> Motivated by the information bottleneck principle and physics-informed modeling, we propose a hierarchically narrowing LSTM architecture where each layer's hidden dimensionality reflects the progressive signal compression along the Sun→L1→GEO→LEO→Ground causal chain. Rather than uniform hidden size across layers, we constrain each stage to a reduced representation consistent with the decreasing degrees of freedom in the physical system — from the high-variance raw solar wind to the sparse, localized ground GIC response.

That framing is defensible, cites real theory, and is honest that the exact sizes are a design choice validated empirically rather than derived analytically.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATA_ROOT = Path("data/ml/standardized")
DEFAULT_OUTPUT_ROOT = Path("data/reports/models/lstm_classifier")
DEFAULT_METADATA_DIRNAME = "metadata"

TRAIN_FILE = "train.parquet"
VAL_FILE = "val.parquet"
TEST_FILE = "test.parquet"

TARGET_COLS = [
    "target_geq_p95_30m",
    "target_geq_p99_30m",
    "target_geq_p95_60m",
    "target_geq_p99_60m",
    "target_geq_p95_120m",
    "target_geq_p99_120m",
]

ID_COLS = ["timestamp", "station", "year", "month", "yyyymm"]
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train compact PyTorch LSTM classifiers with optimized lazy sequence construction."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--targets", nargs="*", default=None)
    parser.add_argument("--feature-columns-json", type=Path, default=None)
    parser.add_argument("--reduced-features-json", type=Path, default=None)
    parser.add_argument("--reduced-features-csv", type=Path, default=None)
    parser.add_argument("--top-k-features", type=int, default=20)
    parser.add_argument("--lookback-steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument(
        "--layer-sizes", type=str, default=None,
        help="Comma-separated hidden sizes per LSTM layer, e.g. '32,24,16,8'. "
             "Overrides --hidden-size and --num-layers when set. "
             "Encodes physics chain: Sun(input) -> L1 -> GEO -> LEO -> Ground(output)."
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--threshold-metric", choices=["f1", "f2", "balanced_accuracy"], default="f2")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--interop-threads", type=int, default=1)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_threads(cpu_threads: int, interop_threads: int) -> None:
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError:
        pass


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def resolve_targets(args: argparse.Namespace) -> list[str]:
    if args.targets:
        bad = [t for t in args.targets if t not in TARGET_COLS]
        if bad:
            raise ValueError(f"Unsupported targets requested: {bad}")
        return list(args.targets)
    return list(TARGET_COLS)


def load_feature_columns(path: Path) -> list[str]:
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "feature_columns" in data:
        cols = data["feature_columns"]
    elif isinstance(data, list):
        cols = data
    else:
        raise ValueError(f"Unsupported feature columns JSON format: {path}")
    return list(cols)


def load_reduced_feature_columns(args: argparse.Namespace) -> list[str] | None:
    cols: list[str] | None = None
    if args.reduced_features_json is not None:
        data = json.loads(args.reduced_features_json.read_text())
        if isinstance(data, dict):
            cols = list(data.get("feature_columns", data.get("features", [])))
        elif isinstance(data, list):
            cols = list(data)
    elif args.reduced_features_csv is not None and args.reduced_features_csv.exists():
        df = pd.read_csv(args.reduced_features_csv)
        cols = df["feature"].dropna().astype(str).tolist() if "feature" in df.columns else df.iloc[:, 0].dropna().astype(str).tolist()

    if cols is None:
        return None

    seen = set()
    deduped = [c for c in cols if not (c in seen or seen.add(c))]
    return deduped[:args.top_k_features] if args.top_k_features else deduped


def read_split(path: Path, n_rows: int | None = None) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_parquet(path).head(n_rows) if n_rows is not None else pl.read_parquet(path)


def to_optimized_xy(
    df: pl.DataFrame,
    target_col: str,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    df_sorted = (
        df.with_columns(pl.col("station").str.to_uppercase())
        .sort(["station", "timestamp"])
    )

    X = df_sorted.select(feature_cols).to_numpy().astype(np.float32)
    y = df_sorted.select(target_col).fill_null(0).cast(pl.Int8).to_numpy().squeeze()

    meta_cols = [c for c in ID_COLS if c in df_sorted.columns]
    meta_pd = df_sorted.select(meta_cols).to_pandas()
    stations_array = df_sorted.select("station").to_numpy().squeeze().astype(str)

    return X, y, meta_pd, stations_array


def fit_and_transform_numpy(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Vectorized computation of medians
    medians = np.nanmedian(X_train, axis=0)
    medians = np.nan_to_num(medians, nan=0.0)

    # Memory-efficient column-wise imputation
    for col_idx in range(X_train.shape[1]):
        X_train[np.isnan(X_train[:, col_idx]), col_idx] = medians[col_idx]
        X_val[np.isnan(X_val[:, col_idx]), col_idx] = medians[col_idx]
        X_test[np.isnan(X_test[:, col_idx]), col_idx] = medians[col_idx]

    # Fully vectorized, in-place standardization
    means = X_train.mean(axis=0)
    stds = X_train.std(axis=0) + 1e-8

    X_train -= means
    X_train /= stds

    X_val -= means
    X_val /= stds

    X_test -= means
    X_test /= stds

    return X_train, X_val, X_test


def build_endpoint_arrays_vectorized(stations: np.ndarray, lookback_steps: int) -> tuple[np.ndarray, np.ndarray]:
    if len(stations) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)

    change_mask = stations[1:] != stations[:-1]
    split_indices = np.where(change_mask)[0] + 1
    station_blocks = np.split(np.arange(len(stations)), split_indices)

    starts_list = []
    ends_list = []

    for block in station_blocks:
        length = len(block)
        if length < lookback_steps:
            continue
        valid_sequences = length - lookback_steps + 1
        range_arr = np.arange(valid_sequences)

        starts_list.append(block[0] + range_arr)
        ends_list.append(block[0] + range_arr + lookback_steps - 1)

    if not starts_list:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)

    return np.concatenate(starts_list), np.concatenate(ends_list)


class LazyStationSequenceDataset(Dataset):
    def __init__(self, X_rows: np.ndarray, y_rows: np.ndarray, meta_rows: pd.DataFrame, starts: np.ndarray, ends: np.ndarray) -> None:
        self.X_rows = X_rows
        self.y_rows = y_rows.astype(np.float32)
        self.meta_rows = meta_rows
        self.start_indices = starts
        self.end_indices = ends

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.start_indices[idx]
        end = self.end_indices[idx]
        return torch.from_numpy(self.X_rows[start : end + 1]), torch.tensor(self.y_rows[end], dtype=torch.float32)

    def get_metadata_frame(self) -> pd.DataFrame:
        return self.meta_rows.iloc[self.end_indices].reset_index(drop=True) if len(self.end_indices) > 0 else self.meta_rows.iloc[0:0].copy()

    def get_labels(self) -> np.ndarray:
        return self.y_rows[self.end_indices].astype(np.int8) if len(self.end_indices) > 0 else np.empty((0,), dtype=np.int8)


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float,
                 layer_sizes: list[int] | None = None) -> None:
        """
        Physics-informed LSTM classifier.

        When layer_sizes is provided, each LSTM layer has its own hidden size,
        encoding the causal propagation chain:
            Sun (input) -> L1 -> GEO -> LEO -> Ground (output/logit)

        Example: layer_sizes=[32, 24, 16, 8]
            Layer 0: input_size -> 32   (L1 proxy)
            Layer 1: 32 -> 24           (GEO proxy)
            Layer 2: 24 -> 16           (LEO proxy)
            Layer 3: 16 -> 8            (near-Ground)
            Head:    8 -> 1             (GIC logit)

        When layer_sizes is None, falls back to uniform hidden_size x num_layers.
        """
        super().__init__()
        self.dropout_p = dropout

        # Resolve layer size list
        sizes: list[int] = layer_sizes if layer_sizes is not None else [hidden_size] * num_layers

        # Stack individual single-layer LSTMs so each can have its own hidden size
        self.lstm_layers = nn.ModuleList()
        in_size = input_size
        for h in sizes:
            self.lstm_layers.append(
                nn.LSTM(input_size=in_size, hidden_size=h, num_layers=1, batch_first=True)
            )
            in_size = h

        self.dropout = nn.Dropout(dropout)
        final_hidden = sizes[-1]
        self.head = nn.Sequential(
            nn.Linear(final_hidden, max(final_hidden // 2, 1)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(final_hidden // 2, 1), 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for i, lstm in enumerate(self.lstm_layers):
            out, _ = lstm(out)
            # Apply dropout between layers but not after the last one
            if i < len(self.lstm_layers) - 1:
                out = self.dropout(out)
        last_hidden = self.dropout(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    denominator = ((tp + fn) * (fn + tn)) + ((tp + fp) * (fp + tn))
    hss = float(2 * (tp * tn - fp * fn) / denominator) if denominator != 0 else float("nan")

    has_two_classes = len(np.unique(y_true)) >= 2
    y_prob_clipped = np.clip(y_prob, 1e-8, 1 - 1e-8)

    return {
        "threshold": float(threshold), "rows": int(len(y_true)),
        "event_rate": float(np.mean(y_true)), "pred_rate": float(np.mean(y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_two_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_two_classes else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob_clipped, labels=[0, 1])),
        "hss": hss, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray, metric_name: str) -> tuple[float, pd.DataFrame]:
    rows = [compute_metrics(y_true, y_prob, float(thr)) for thr in THRESHOLD_GRID]
    grid_df = pd.DataFrame(rows).sort_values(by=[metric_name, "pr_auc", "recall"], ascending=[False, False, False]).reset_index(drop=True)
    return float(grid_df.iloc[0]["threshold"]), grid_df


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None = None
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, total_count = 0.0, 0

    # Determine execution context for mixed precision
    amp_context = torch.autocast(device_type=device.type) if device.type in ["cuda", "mps"] else contextlib.nullcontext()

    # Use inference mode when evaluating
    grad_context = contextlib.nullcontext() if is_train else torch.inference_mode()

    with grad_context:
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with amp_context:
                logits = model(xb)
                loss = criterion(logits, yb)

            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            n = yb.shape[0]
            total_loss += float(loss.item()) * n
            total_count += n

    return total_loss / max(total_count, 1)


@torch.inference_mode()
def predict_probabilities(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    amp_context = torch.autocast(device_type=device.type) if device.type in ["cuda", "mps"] else contextlib.nullcontext()

    probs = []
    with amp_context:
        for xb, _ in loader:
            logits = model(xb.to(device, non_blocking=True))
            probs.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(probs).astype(np.float32)


def save_predictions(meta: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray, threshold: float, out_path: Path, target_col: str) -> None:
    pred_df = meta.copy()
    pred_df[target_col] = y_true.astype(int)
    pred_df["y_prob"] = y_prob.astype(float)
    pred_df["y_pred"] = (y_prob >= threshold).astype(int)
    pred_df.to_parquet(out_path, index=False)


def parse_layer_sizes(layer_sizes_str: str | None) -> list[int] | None:
    """Parse '--layer-sizes 32,24,16,8' into [32, 24, 16, 8], or None if not set."""
    if layer_sizes_str is None:
        return None
    try:
        sizes = [int(s.strip()) for s in layer_sizes_str.split(",")]
    except ValueError:
        raise ValueError(f"--layer-sizes must be comma-separated integers, got: {layer_sizes_str!r}")
    if any(s < 1 for s in sizes):
        raise ValueError(f"All layer sizes must be >= 1, got: {sizes}")
    return sizes


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    configure_torch_threads(args.cpu_threads, args.interop_threads)
    device = resolve_device(args.device)

    all_feature_cols = load_feature_columns(args.feature_columns_json or (args.data_root / DEFAULT_METADATA_DIRNAME / "feature_columns.json"))
    reduced_feature_cols = load_reduced_feature_columns(args)
    targets = resolve_targets(args)
    ensure_dir(args.output_root)
    all_summary_rows = []

    # Initialize Automatic Mixed Precision Scaler
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    for target_col in targets:
        output_root = args.output_root / target_col
        model_dir, metrics_dir, preds_dir = output_root / "artifacts", output_root / "metrics", output_root / "predictions"
        if output_root.exists() and not args.force:
            print(f"[info] Skipping existing output: {output_root}")
            continue

        ensure_dir(model_dir); ensure_dir(metrics_dir); ensure_dir(preds_dir)

        train_df = read_split(args.data_root / target_col / TRAIN_FILE, args.max_train_rows)
        val_df = read_split(args.data_root / target_col / VAL_FILE, args.max_val_rows)
        test_df = read_split(args.data_root / target_col / TEST_FILE, args.max_test_rows)

        feature_cols = [c for c in (reduced_feature_cols if reduced_feature_cols is not None else all_feature_cols) if c in train_df.columns]

        X_tr, y_tr, m_tr, s_tr = to_optimized_xy(train_df, target_col, feature_cols)
        X_va, y_va, m_va, s_va = to_optimized_xy(val_df, target_col, feature_cols)
        X_te, y_te, m_te, s_te = to_optimized_xy(test_df, target_col, feature_cols)
        del train_df, val_df, test_df

        X_tr, X_va, X_te = fit_and_transform_numpy(X_tr, X_va, X_te)

        starts_tr, ends_tr = build_endpoint_arrays_vectorized(s_tr, args.lookback_steps)
        starts_va, ends_va = build_endpoint_arrays_vectorized(s_va, args.lookback_steps)
        starts_te, ends_te = build_endpoint_arrays_vectorized(s_te, args.lookback_steps)

        train_ds = LazyStationSequenceDataset(X_tr, y_tr, m_tr, starts_tr, ends_tr)
        val_ds = LazyStationSequenceDataset(X_va, y_va, m_va, starts_va, ends_va)
        test_ds = LazyStationSequenceDataset(X_te, y_te, m_te, starts_te, ends_te)

        y_train_seq, y_val_seq, y_test_seq = train_ds.get_labels(), val_ds.get_labels(), test_ds.get_labels()

        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.num_workers,
                                  pin_memory=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers,
                                pin_memory=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.num_workers,
                                 pin_memory=False)

        model = LSTMClassifier(
            input_size=X_tr.shape[1],
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            layer_sizes=parse_layer_sizes(args.layer_sizes),
        ).to(device)

        pos_ratio = float(np.sum(y_train_seq == 0)) / float(max(np.sum(y_train_seq == 1), 1))
        pos_weight = torch.tensor([math.sqrt(pos_ratio)], dtype=torch.float32, device=device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

        history_rows = []
        best_state = None
        best_val_metric = -math.inf
        patience_left = args.patience

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            train_loss = run_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler)
            val_loss = run_epoch(model, val_loader, criterion, None, device, scaler=None)

            val_prob = predict_probabilities(model, val_loader, device)
            current_val_metrics = compute_metrics(y_val_seq.astype(int), val_prob, 0.5)
            val_score = current_val_metrics[args.threshold_metric]

            history_rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_score": val_score})
            print(f"[epoch] target={target_col} | epoch={epoch}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_{args.threshold_metric}={val_score:.4f} | seconds={time.perf_counter() - epoch_start:.1f}")

            if val_score > best_val_metric:
                best_val_metric = val_score
                patience_left = args.patience
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        assert best_state is not None
        model.load_state_dict(best_state)

        train_prob = predict_probabilities(model, train_loader, device)
        val_prob = predict_probabilities(model, val_loader, device)
        test_prob = predict_probabilities(model, test_loader, device)

        best_threshold, threshold_grid = select_threshold(y_val_seq.astype(int), val_prob, args.threshold_metric)

        train_metrics = compute_metrics(y_train_seq.astype(int), train_prob, best_threshold)
        val_metrics = compute_metrics(y_val_seq.astype(int), val_prob, best_threshold)
        test_metrics = compute_metrics(y_test_seq.astype(int), test_prob, best_threshold)

        save_predictions(train_ds.get_metadata_frame(), y_train_seq.astype(int), train_prob, best_threshold, preds_dir / "train_predictions.parquet", target_col)
        save_predictions(val_ds.get_metadata_frame(), y_val_seq.astype(int), val_prob, best_threshold, preds_dir / "val_predictions.parquet", target_col)
        save_predictions(test_ds.get_metadata_frame(), y_test_seq.astype(int), test_prob, best_threshold, preds_dir / "test_predictions.parquet", target_col)

        pd.DataFrame(history_rows).to_csv(metrics_dir / "training_history.csv", index=False)
        threshold_grid.to_csv(metrics_dir / "validation_threshold_grid.csv", index=False)
        pd.DataFrame([{"split": "train", **train_metrics}, {"split": "val", **val_metrics}, {"split": "test", **test_metrics}]).to_csv(metrics_dir / "metrics_summary.csv", index=False)

        torch.save(model.state_dict(), model_dir / "model.pt")
        all_summary_rows.append({"target": target_col, "selected_threshold": best_threshold, "train_f2": train_metrics["f2"], "val_f2": val_metrics["f2"], "test_f2": test_metrics["f2"]})
        print(f"[ok] completed target: {target_col} | best_threshold={best_threshold:.2f} | val_f2={val_metrics['f2']:.4f} | test_f2={test_metrics['f2']:.4f}")

        del model, optimizer, criterion
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(all_summary_rows).to_csv(args.output_root / "summary_metrics.csv", index=False)
    print("\nProcessing complete.")


if __name__ == "__main__":
    main()

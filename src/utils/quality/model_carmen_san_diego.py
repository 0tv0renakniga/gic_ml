#!/usr/bin/env python3
"""
Interactive Plotly view for source-group signal screening against classification and regression targets.

Outputs
- output/source_group_signal_heatmap.html
- output/source_group_summary.csv
- output/top_feature_signal.csv

Usage
uv run src/eda/source_group_signal_view.py --help
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DEFAULT_CLASSIFICATION_PATH = Path("data/ml/classification/train.parquet")
DEFAULT_REGRESSION_PATH = Path("data/ml/regression/train.parquet")
DEFAULT_METADATA_PATH = Path("data/ml/metadata/feature_columns.json")
DEFAULT_OUTPUT_DIR = Path("output")

CLASS_TARGET = "y_event_t_plus_60"
REG_TARGET = "y_gic_proxy_t_plus_60"


SOURCE_PATTERNS = [
    ("Ground", [r"^abs_dbdt", r"^gic_proxy", r"^db[nehz]", r"^dbht", r"^station", r"^mlt", r"^ut_", r"^doy_", r"^local_", r"^lat", r"^lon", r"^maglat", r"^magcolat"]),
    ("L1", [r"^bz", r"^bt", r"^by", r"^speed", r"^proton", r"^flowpressure", r"^flow_pressure", r"^density", r"^ey", r"^newell", r"^epsilon", r"^omni", r"^percentinterpolation", r"^timeshift"]),
    ("Sun", [r"^xrs", r"^xray", r"^solar", r"^flare"]),
    ("GEO", [r"^bgsm", r"^bvdh", r"^btotal", r"^magvalid", r"^dqf", r"^qualitysummary", r"^orbit", r"^goes"]),
    ("LEO", [r"^swarm", r"^chaos", r"^residual", r"^nvalid", r"^fmissingfrac", r"^bmissingfrac", r"^flagsf", r"^flagsb", r"^lastseen", r"^timesinceobservation", r"^hasrecentpass"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build interactive Plotly signal view for source groups.")
    parser.add_argument("--classification-path", type=Path, default=DEFAULT_CLASSIFICATION_PATH)
    parser.add_argument("--regression-path", type=Path, default=DEFAULT_REGRESSION_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-rows", type=int, default=300000)
    parser.add_argument("--top-n", type=int, default=20)
    return parser.parse_args()


def load_feature_columns(path: Path) -> list[str]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("feature_columns"), list):
        return payload["feature_columns"]
    raise ValueError(f"Unsupported feature_columns.json format: {path}")


def detect_source_group(col: str) -> str:
    name = col.lower()
    for group, patterns in SOURCE_PATTERNS:
        for pattern in patterns:
            if re.search(pattern, name):
                return group
    return "Other"

def sanitize_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    block = df[cols].copy()

    bool_cols = block.select_dtypes(include=["bool", "boolean"]).columns
    if len(bool_cols) > 0:
        block[bool_cols] = block[bool_cols].astype("float32")

    object_cols = block.select_dtypes(include=["object"]).columns
    if len(object_cols) > 0:
        lower = block[object_cols].astype(str).apply(lambda s: s.str.lower())
        for col in object_cols:
            mask = lower[col].isin(["true", "false"])
            if mask.any():
                block.loc[mask, col] = lower.loc[mask, col].map({"true": 1.0, "false": 0.0})

    block = block.apply(pd.to_numeric, errors="coerce")
    return block.astype("float32")

def sample_frame(df: pl.DataFrame, n: int) -> pl.DataFrame:
    if df.height <= n:
        return df
    frac = n / df.height
    if CLASS_TARGET in df.columns:
        pos = df.filter(pl.col(CLASS_TARGET) == 1)
        neg = df.filter(pl.col(CLASS_TARGET) == 0)
        pos_n = max(1, int(round(pos.height * frac))) if pos.height else 0
        neg_n = max(1, int(round(neg.height * frac))) if neg.height else 0
        sampled = []
        if pos_n:
            sampled.append(pos.sample(n=min(pos_n, pos.height), shuffle=True, seed=42))
        if neg_n:
            sampled.append(neg.sample(n=min(neg_n, neg.height), shuffle=True, seed=42))
        out = pl.concat(sampled) if sampled else df.sample(n=n, shuffle=True, seed=42)
        if out.height > n:
            out = out.sample(n=n, shuffle=True, seed=42)
        return out
    return df.sample(n=n, shuffle=True, seed=42)


def compute_feature_signal(pdf: pd.DataFrame, feature_cols: list[str], class_target: str | None, reg_target: str | None) -> pd.DataFrame:
    numeric = sanitize_numeric(pdf, feature_cols)
    rows = []

    y_class = pd.to_numeric(pdf[class_target], errors="coerce") if class_target and class_target in pdf.columns else None
    y_reg = pd.to_numeric(pdf[reg_target], errors="coerce") if reg_target and reg_target in pdf.columns else None

    for col in feature_cols:
        x = numeric[col]
        non_null_frac = float(x.notna().mean())
        std = float(x.std(skipna=True)) if x.notna().any() else np.nan

        class_corr = np.nan
        event_lift = np.nan
        if y_class is not None:
            valid = x.notna() & y_class.notna()
            if valid.sum() > 10 and x[valid].nunique() > 1 and y_class[valid].nunique() > 1:
                class_corr = float(x[valid].corr(y_class[valid]))
                x_valid = x[valid].astype("float32")
                q_hi = float(np.nanquantile(x_valid.to_numpy(), 0.9))
                q_lo = float(np.nanquantile(x_valid.to_numpy(), 0.1))
                hi_mask = valid & (x >= q_hi)
                lo_mask = valid & (x <= q_lo)

                if hi_mask.sum() > 0 and lo_mask.sum() > 0:
                    event_lift = float(y_class[hi_mask].mean() - y_class[lo_mask].mean())

        reg_corr = np.nan
        if y_reg is not None:
            valid = x.notna() & y_reg.notna()
            if valid.sum() > 10 and x[valid].nunique() > 1 and y_reg[valid].nunique() > 1:
                reg_corr = float(x[valid].corr(y_reg[valid]))

        rows.append(
            {
                "feature": col,
                "source_group": detect_source_group(col),
                "non_null_frac": non_null_frac,
                "std": std,
                "class_corr": class_corr,
                "abs_class_corr": abs(class_corr) if pd.notna(class_corr) else np.nan,
                "event_lift_p90_p10": event_lift,
                "abs_event_lift": abs(event_lift) if pd.notna(event_lift) else np.nan,
                "reg_corr": reg_corr,
                "abs_reg_corr": abs(reg_corr) if pd.notna(reg_corr) else np.nan,
            }
        )

    return pd.DataFrame(rows)


def build_group_summary(feature_signal: pd.DataFrame) -> pd.DataFrame:
    summary = (
        feature_signal.groupby("source_group", dropna=False)
        .agg(
            n_features=("feature", "count"),
            mean_abs_class_corr=("abs_class_corr", "mean"),
            max_abs_class_corr=("abs_class_corr", "max"),
            mean_abs_event_lift=("abs_event_lift", "mean"),
            max_abs_event_lift=("abs_event_lift", "max"),
            mean_abs_reg_corr=("abs_reg_corr", "mean"),
            max_abs_reg_corr=("abs_reg_corr", "max"),
            mean_non_null_frac=("non_null_frac", "mean"),
        )
        .reset_index()
    )
    summary["composite_score"] = summary[["mean_abs_class_corr", "mean_abs_event_lift", "mean_abs_reg_corr"]].fillna(0).mean(axis=1)
    summary = summary.sort_values("composite_score", ascending=False)
    return summary


def build_plot(summary: pd.DataFrame, top_features: pd.DataFrame, output_html: Path) -> None:
    heat_cols = [
        "mean_abs_class_corr",
        "max_abs_class_corr",
        "mean_abs_event_lift",
        "mean_abs_reg_corr",
        "mean_non_null_frac",
    ]

    z = summary[heat_cols].fillna(0).to_numpy()
    y = summary["source_group"].tolist()
    x = [
        "mean |corr| cls",
        "max |corr| cls",
        "mean |lift| cls",
        "mean |corr| reg",
        "mean avail",
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.5, 0.5],
        specs=[[{"type": "heatmap"}, {"type": "bar"}]],
        subplot_titles=("Source-group signal summary", "Top features by combined score"),
    )

    fig.add_trace(
        go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale="Viridis",
            colorbar=dict(title="score"),
            hovertemplate="group=%{y}<br>metric=%{x}<br>value=%{z:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=top_features["combined_score"],
            y=top_features["feature"],
            orientation="h",
            customdata=np.stack([
                top_features["source_group"],
                top_features["abs_class_corr"].fillna(0),
                top_features["abs_event_lift"].fillna(0),
                top_features["abs_reg_corr"].fillna(0),
                top_features["non_null_frac"].fillna(0),
            ], axis=1),
            hovertemplate=(
                "feature=%{y}<br>score=%{x:.4f}<br>group=%{customdata[0]}"
                "<br>|corr| cls=%{customdata[1]:.4f}"
                "<br>|lift| cls=%{customdata[2]:.4f}"
                "<br>|corr| reg=%{customdata[3]:.4f}"
                "<br>avail=%{customdata[4]:.3f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title={
            "text": "Source-group signal vs targets<br><span style='font-size: 14px; font-weight: normal;'>Interactive screening view for feature pruning before LightGBM and logistic regression</span>"
        },
        showlegend=False,
    )
    fig.update_xaxes(title_text="metric", row=1, col=1)
    fig.update_yaxes(title_text="group", row=1, col=1)
    fig.update_xaxes(title_text="combined score", row=1, col=2)
    fig.update_yaxes(title_text="feature", row=1, col=2, automargin=True)
    fig.write_html(output_html, include_plotlyjs="cdn")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = load_feature_columns(args.metadata_path)

    cls_df = pl.read_parquet(args.classification_path)
    reg_df = pl.read_parquet(args.regression_path)

    cls_keep = [c for c in feature_cols if c in cls_df.columns] + ([CLASS_TARGET] if CLASS_TARGET in cls_df.columns else [])
    reg_keep = [c for c in feature_cols if c in reg_df.columns] + ([REG_TARGET] if REG_TARGET in reg_df.columns else [])

    cls_df = sample_frame(cls_df.select(cls_keep), args.sample_rows)
    reg_df = sample_frame(reg_df.select(reg_keep), args.sample_rows)

    merged = cls_df.to_pandas()
    reg_pdf = reg_df.to_pandas()
    if REG_TARGET in reg_pdf.columns:
        merged[REG_TARGET] = reg_pdf[REG_TARGET].reindex(merged.index)

    usable_features = [c for c in feature_cols if c in merged.columns]
    feature_signal = compute_feature_signal(merged, usable_features, CLASS_TARGET, REG_TARGET)
    feature_signal["combined_score"] = feature_signal[["abs_class_corr", "abs_event_lift", "abs_reg_corr"]].fillna(0).mean(axis=1)

    summary = build_group_summary(feature_signal)
    top_features = feature_signal.sort_values("combined_score", ascending=False).head(args.top_n).sort_values("combined_score", ascending=True)

    summary_path = args.output_dir / "source_group_summary.csv"
    top_path = args.output_dir / "top_feature_signal.csv"
    html_path = args.output_dir / "source_group_signal_heatmap.html"

    summary.to_csv(summary_path, index=False)
    feature_signal.sort_values("combined_score", ascending=False).to_csv(top_path, index=False)
    build_plot(summary, top_features, html_path)

    print(f"Wrote {summary_path}")
    print(f"Wrote {top_path}")
    print(f"Wrote {html_path}")


if __name__ == "__main__":
    main()

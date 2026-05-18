#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import pandas as pd


PLOT_COLS = ["f_nT", "b_north_nT", "b_east_nT", "b_center_nT", "radius_m"]


def load_all_parquets(input_dir: Path) -> pd.DataFrame:
    files = sorted(input_dir.rglob("swarm_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {input_dir}")

    dfs = []
    for path in files:
        df = pd.read_parquet(path)
        df["source_file"] = path.name
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out["month"] = out["timestamp"].dt.strftime("%Y-%m")
    return out.sort_values(["satellite", "timestamp"]).reset_index(drop=True)


def monthly_row_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["satellite", "month"], as_index=False)
        .agg(
            rows=("timestamp", "size"),
            min_time=("timestamp", "min"),
            max_time=("timestamp", "max"),
        )
        .sort_values(["satellite", "month"])
        .reset_index(drop=True)
    )
    out["month_start"] = pd.to_datetime(out["month"] + "-01")
    out["expected_rows"] = out["month_start"].dt.days_in_month * 86400
    out["row_diff"] = out["rows"] - out["expected_rows"]
    out["coverage_frac"] = out["rows"] / out["expected_rows"]
    return out


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["f_nT", "b_north_nT", "b_east_nT", "b_center_nT"]
    parts = []
    for col in cols:
        out = (
            df.groupby(["satellite", "month"], as_index=False)[col]
            .apply(lambda s: s.isna().mean())
            .rename(columns={col: "missing_frac"})
        )
        out["column"] = col
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def flag_summary(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for flag_col in ["flags_f", "flags_b"]:
        out = (
            df.groupby(["satellite", "month", flag_col], as_index=False)
            .size()
            .rename(columns={"size": "count", flag_col: "flag_value"})
        )
        out["flag_column"] = flag_col
        parts.append(out)
    out = pd.concat(parts, ignore_index=True)
    out["fraction"] = out.groupby(["satellite", "month", "flag_column"])["count"].transform(lambda s: s / s.sum())
    return out.sort_values(["satellite", "month", "flag_column", "flag_value"]).reset_index(drop=True)


def timestamp_gaps(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for sat, g in df.groupby("satellite"):
        tmp = g[["timestamp"]].drop_duplicates().sort_values("timestamp").copy()
        tmp["gap_sec"] = tmp["timestamp"].diff().dt.total_seconds()
        tmp["satellite"] = sat
        parts.append(tmp[tmp["gap_sec"].notna()])
    return pd.concat(parts, ignore_index=True)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sat, g in df.groupby("satellite"):
        for col in PLOT_COLS:
            s = pd.to_numeric(g[col], errors="coerce")
            rows.append(
                {
                    "satellite": sat,
                    "column": col,
                    "count": int(s.count()),
                    "missing_frac": float(s.isna().mean()),
                    "mean": s.mean(),
                    "std": s.std(),
                    "min": s.min(),
                    "p01": s.quantile(0.01),
                    "p50": s.quantile(0.50),
                    "p99": s.quantile(0.99),
                    "max": s.max(),
                }
            )
    return pd.DataFrame(rows).sort_values(["satellite", "column"]).reset_index(drop=True)


def plot_monthly_rows(monthly_rows: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for sat, g in monthly_rows.groupby("satellite"):
        ax.plot(g["month"], g["rows"], marker="o", label=sat)
    ax.set_title("Swarm monthly row counts by satellite")
    ax.set_ylabel("Rows")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_row_counts.png", dpi=200)
    plt.close(fig)


def plot_gap_histogram(gaps: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gaps["gap_sec"].clip(upper=300), bins=100)
    ax.set_title("Timestamp gap histogram (sec, clipped at 300)")
    ax.set_xlabel("Gap seconds")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "timestamp_gap_histogram.png", dpi=200)
    plt.close(fig)


def plot_missing_f(monthly_missing: pd.DataFrame, output_dir: Path) -> None:
    tmp = monthly_missing[monthly_missing["column"] == "f_nT"].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    for sat, g in tmp.groupby("satellite"):
        ax.plot(g["month"], g["missing_frac"], marker="o", label=sat)
    ax.set_title("Monthly missing fraction for f_nT")
    ax.set_ylabel("Missing fraction")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_missing_f.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic EDA for interim Swarm parquet files.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/interim/swarm"),
        help="Directory containing interim Swarm parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/figures/eda/interim/swarm"),
        help="Directory for EDA outputs",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_all_parquets(args.input_dir)

    monthly_rows = monthly_row_summary(df)
    monthly_missing = missingness_summary(df)
    flags = flag_summary(df)
    gaps = timestamp_gaps(df)
    numeric = numeric_summary(df)

    monthly_rows.to_csv(args.output_dir / "monthly_row_summary.csv", index=False)
    monthly_missing.to_csv(args.output_dir / "monthly_missingness_summary.csv", index=False)
    flags.to_csv(args.output_dir / "flag_summary.csv", index=False)
    gaps.to_csv(args.output_dir / "timestamp_gaps.csv", index=False)
    numeric.to_csv(args.output_dir / "numeric_summary.csv", index=False)

    plot_monthly_rows(monthly_rows, args.output_dir)
    plot_gap_histogram(gaps, args.output_dir)
    plot_missing_f(monthly_missing, args.output_dir)


if __name__ == "__main__":
    main()

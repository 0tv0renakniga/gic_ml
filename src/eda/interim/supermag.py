#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PERTURBATION_COLS = [
    "dbn_nez_nt",
    "dbe_nez_nt",
    "dbz_nez_nt",
    "dbn_geo_nt",
    "dbe_geo_nt",
    "dbz_geo_nt",
]

METADATA_COLS = [
    "glon_deg",
    "glat_deg",
    "mlt_hour",
    "mcolat_deg",
    "decl_deg",
    "sza_deg",
]


def load_all_parquets(input_dir: Path) -> pd.DataFrame:
    files = sorted(input_dir.rglob("supermag_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {input_dir}")

    frames = []
    for path in files:
        df = pd.read_parquet(path)
        df["source_file"] = path.name
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)

    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    elif "tval" in out.columns:
        out["timestamp"] = pd.to_datetime(out["tval"], unit="s", utc=True, errors="coerce")
    else:
        raise ValueError("Expected timestamp or tval column in SuperMAG interim data.")

    if "station" not in out.columns:
        if "source_station" in out.columns:
            out["station"] = out["source_station"].astype(str)
        elif "iaga" in out.columns:
            out["station"] = out["iaga"].astype(str)
        else:
            raise ValueError("Expected station/source_station/iaga column in SuperMAG interim data.")

    out = out.dropna(subset=["timestamp", "station"]).copy()
    out["station"] = out["station"].astype(str)
    out["month"] = out["timestamp"].dt.strftime("%Y-%m")
    out = out.sort_values(["station", "timestamp"]).reset_index(drop=True)
    return out


def monthly_row_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["station", "month"], as_index=False)
        .agg(
            rows=("timestamp", "size"),
            n_unique_timestamps=("timestamp", "nunique"),
            min_time=("timestamp", "min"),
            max_time=("timestamp", "max"),
        )
        .sort_values(["station", "month"])
        .reset_index(drop=True)
    )

    out["month_start"] = pd.to_datetime(out["month"] + "-01", utc=True)
    out["expected_rows"] = out["month_start"].dt.days_in_month * 24 * 60
    out["row_diff"] = out["rows"] - out["expected_rows"]
    out["coverage_frac"] = out["rows"] / out["expected_rows"]
    return out


def duplicate_key_summary(df: pd.DataFrame) -> pd.DataFrame:
    dupes = df[df.duplicated(subset=["station", "timestamp"], keep=False)].copy()
    if dupes.empty:
        return pd.DataFrame(
            columns=[
                "station",
                "month",
                "duplicate_rows",
                "duplicate_key_count",
                "first_duplicate_time",
                "last_duplicate_time",
            ]
        )

    keys = dupes[["station", "timestamp"]].drop_duplicates()
    key_counts = (
        keys.assign(month=keys["timestamp"].dt.strftime("%Y-%m"))
        .groupby(["station", "month"], as_index=False)
        .size()
        .rename(columns={"size": "duplicate_key_count"})
    )
    row_counts = (
        dupes.assign(month=dupes["timestamp"].dt.strftime("%Y-%m"))
        .groupby(["station", "month"], as_index=False)
        .agg(
            duplicate_rows=("timestamp", "size"),
            first_duplicate_time=("timestamp", "min"),
            last_duplicate_time=("timestamp", "max"),
        )
    )
    out = row_counts.merge(key_counts, on=["station", "month"], how="left")
    return out.sort_values(["station", "month"]).reset_index(drop=True)


def timestamp_gaps(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for station, g in df.groupby("station"):
        ts = g[["timestamp"]].drop_duplicates().sort_values("timestamp").copy()
        ts["gap_min"] = ts["timestamp"].diff().dt.total_seconds() / 60.0
        ts["station"] = station
        parts.append(ts[ts["gap_min"].notna()])

    if not parts:
        return pd.DataFrame(columns=["timestamp", "gap_min", "station", "month"])

    out = pd.concat(parts, ignore_index=True)
    out["month"] = out["timestamp"].dt.strftime("%Y-%m")
    return out.sort_values(["station", "timestamp"]).reset_index(drop=True)


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary_cols = [c for c in PERTURBATION_COLS + METADATA_COLS if c in df.columns]
    if not summary_cols:
        return pd.DataFrame(columns=["station", "month", "column", "rows", "n_missing", "missing_frac"])

    parts = []
    for col in summary_cols:
        out = (
            df.groupby(["station", "month"], as_index=False)[col]
            .agg(rows="size", n_missing=lambda s: int(s.isna().sum()))
            .sort_values(["station", "month"])
            .reset_index(drop=True)
        )
        out["missing_frac"] = out["n_missing"] / out["rows"]
        out["column"] = col
        parts.append(out)

    return pd.concat(parts, ignore_index=True)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary_cols = [c for c in PERTURBATION_COLS + METADATA_COLS if c in df.columns]
    rows = []
    for station, g in df.groupby("station"):
        for col in summary_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            rows.append(
                {
                    "station": station,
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
    return pd.DataFrame(rows).sort_values(["station", "column"]).reset_index(drop=True)


def plot_station_month_coverage(monthly_rows: pd.DataFrame, output_dir: Path) -> None:
    if monthly_rows.empty:
        return

    pivot = monthly_rows.pivot(index="station", columns="month", values="coverage_frac").sort_index()
    fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 0.45), max(4, len(pivot) * 0.35)))
    im = ax.imshow(pivot.values, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_title("SuperMAG monthly coverage fraction by station")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=90)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Coverage fraction")
    fig.tight_layout()
    fig.savefig(output_dir / "coverage_heatmap_station_month.png", dpi=200)
    plt.close(fig)


def plot_gap_histogram(gaps: pd.DataFrame, output_dir: Path) -> None:
    if gaps.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gaps["gap_min"].clip(upper=240), bins=120)
    ax.set_title("SuperMAG timestamp gap histogram (minutes, clipped at 240)")
    ax.set_xlabel("Gap (minutes)")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "timestamp_gap_histogram.png", dpi=200)
    plt.close(fig)


def plot_missingness_heatmap(missing: pd.DataFrame, output_dir: Path) -> None:
    if missing.empty:
        return

    grouped = (
        missing.groupby(["column", "station"], as_index=False)["missing_frac"]
        .mean()
        .pivot(index="column", columns="station", values="missing_frac")
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(max(8, len(grouped.columns) * 0.5), max(4, len(grouped.index) * 0.4)))
    im = ax.imshow(grouped.values, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_title("Mean missingness fraction by column and station")
    ax.set_yticks(range(len(grouped.index)))
    ax.set_yticklabels(grouped.index)
    ax.set_xticks(range(len(grouped.columns)))
    ax.set_xticklabels(grouped.columns, rotation=90)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Missing fraction")
    fig.tight_layout()
    fig.savefig(output_dir / "missingness_heatmap_column_station.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA for interim SuperMAG parquet files.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/interim/supermag"),
        help="Directory containing interim SuperMAG parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/figures/eda/interim/supermag"),
        help="Directory for EDA outputs",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_all_parquets(args.input_dir)
    monthly_rows = monthly_row_summary(df)
    duplicates = duplicate_key_summary(df)
    gaps = timestamp_gaps(df)
    missing = missingness_summary(df)
    numeric = numeric_summary(df)

    monthly_rows.to_csv(args.output_dir / "monthly_row_summary.csv", index=False)
    duplicates.to_csv(args.output_dir / "duplicate_station_timestamp_summary.csv", index=False)
    gaps.to_csv(args.output_dir / "timestamp_gaps.csv", index=False)
    missing.to_csv(args.output_dir / "missingness_summary.csv", index=False)
    numeric.to_csv(args.output_dir / "numeric_summary.csv", index=False)

    plot_station_month_coverage(monthly_rows, args.output_dir)
    plot_gap_histogram(gaps, args.output_dir)
    plot_missingness_heatmap(missing, args.output_dir)

    print(f"Loaded rows: {len(df):,}")
    print(f"Stations: {df['station'].nunique():,}")
    print(f"Time span: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Duplicate key groups: {len(duplicates):,}")
    print(f"Output written to: {args.output_dir}")


if __name__ == "__main__":
    main()


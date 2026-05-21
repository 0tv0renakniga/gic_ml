#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl


DEFAULT_INPUT_ROOT = Path("data/features/engineered")
DEFAULT_OUTPUT_DIR = Path("data/figures/features")

FORECAST_HORIZON_MIN = 60
CLASSIFICATION_TARGET = "y_event_t_plus_60"
REGRESSION_TARGET = "y_gic_proxy_t_plus_60"

ALLOWED_TARGET_COLS = {
    CLASSIFICATION_TARGET,
    REGRESSION_TARGET,
    "target_time",
    "forecast_horizon_min",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect engineered feature tables for quality, leakage risk, and split suitability."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--months", nargs="*", default=None, help="Optional YYYYMM filters.")
    parser.add_argument(
        "--event-threshold",
        type=float,
        default=2.0,
        help="Fallback threshold if y_event_t_plus_60 is unavailable.",
    )
    return parser.parse_args()


def discover_files(input_root: Path, months: list[str] | None) -> list[Path]:
    files = sorted(input_root.rglob("features_*.parquet"))
    if months:
        keep = set(months)
        files = [p for p in files if p.stem.split("_")[-1] in keep]
    return files


def scan_features(files: list[Path]) -> pl.LazyFrame:
    if not files:
        raise FileNotFoundError("No engineered feature parquet files found.")

    lfs = []
    for path in files:
        lf = pl.scan_parquet(str(path))
        schema = set(lf.collect_schema().names())

        if "timestamp" not in schema or "station" not in schema:
            raise ValueError(f"Missing required columns in {path}")

        exprs = [
            pl.col("timestamp").cast(pl.Datetime(time_unit="us", time_zone="UTC"), strict=False).alias("timestamp"),
            pl.col("station").cast(pl.Utf8, strict=False).str.to_uppercase().alias("station"),
        ]
        if "target_time" in schema:
            exprs.append(
                pl.col("target_time").cast(pl.Datetime(time_unit="us", time_zone="UTC"), strict=False).alias("target_time")
            )

        lfs.append(
            lf.with_columns(exprs).filter(
                pl.col("timestamp").is_not_null() & pl.col("station").is_not_null()
            )
        )

    lf = pl.concat(lfs, how="diagonal_relaxed")

    schema = set(lf.collect_schema().names())
    extra_exprs = [
        pl.col("timestamp").dt.strftime("%Y-%m").alias("month"),
        pl.col("timestamp").dt.year().cast(pl.Int16).alias("year"),
    ]
    if "yyyymm" not in schema:
        extra_exprs.append(pl.col("timestamp").dt.strftime("%Y%m").alias("yyyymm"))

    if "mcolat_deg" in schema:
        extra_exprs.append((pl.lit(90.0) - pl.col("mcolat_deg").cast(pl.Float64, strict=False)).alias("magnetic_lat_deg"))
    elif "glat_deg" in schema:
        extra_exprs.append(pl.col("glat_deg").cast(pl.Float64, strict=False).alias("magnetic_lat_deg"))
    else:
        extra_exprs.append(pl.lit(None).cast(pl.Float64).alias("magnetic_lat_deg"))

    lf = lf.with_columns(extra_exprs)

    lf = lf.with_columns(
        pl.when(pl.col("magnetic_lat_deg").is_null())
        .then(None)
        .when(pl.col("magnetic_lat_deg") < -60)
        .then(pl.lit("[-90,-60)"))
        .when(pl.col("magnetic_lat_deg") < -30)
        .then(pl.lit("[-60,-30)"))
        .when(pl.col("magnetic_lat_deg") < 0)
        .then(pl.lit("[-30,0)"))
        .when(pl.col("magnetic_lat_deg") < 30)
        .then(pl.lit("[0,30)"))
        .when(pl.col("magnetic_lat_deg") < 60)
        .then(pl.lit("[30,60)"))
        .otherwise(pl.lit("[60,90]"))
        .alias("magnetic_lat_band")
    )

    return lf.sort(["station", "timestamp"])


def duplicate_key_check(lf: pl.LazyFrame) -> tuple[pl.DataFrame, dict]:
    dup_keys = (
        lf.group_by(["station", "timestamp"])
        .agg(pl.len().alias("n_rows"))
        .filter(pl.col("n_rows") > 1)
    )

    dupes = (
        lf.join(dup_keys.select(["station", "timestamp"]), on=["station", "timestamp"], how="inner")
        .collect(engine="streaming")
    )

    report = {
        "check": "duplicate_station_timestamp",
        "status": "pass" if dupes.is_empty() else "fail",
        "details": f"duplicate_rows={dupes.height}",
    }
    return dupes, report


def exact_target_horizon_check(lf: pl.LazyFrame) -> dict:
    schema = set(lf.collect_schema().names())
    if "target_time" not in schema:
        return {"check": "exact_target_horizon_60m", "status": "fail", "details": "target_time missing"}

    bad = (
        lf.select(
            (
                (
                    (pl.col("target_time").cast(pl.Int64) - pl.col("timestamp").cast(pl.Int64))
                    / 1_000_000
                    / 60
                )
                .ne(FORECAST_HORIZON_MIN)
                | pl.col("target_time").is_null()
            )
            .sum()
            .alias("invalid_rows")
        )
        .collect(engine="streaming")
        .item()
    )

    return {
        "check": "exact_target_horizon_60m",
        "status": "pass" if int(bad) == 0 else "fail",
        "details": f"invalid_rows={int(bad)}",
    }


def forecast_horizon_column_check(lf: pl.LazyFrame) -> dict:
    schema = set(lf.collect_schema().names())
    if "forecast_horizon_min" not in schema:
        return {"check": "forecast_horizon_column", "status": "warn", "details": "forecast_horizon_min missing"}

    bad = (
        lf.select(
            (
                pl.col("forecast_horizon_min")
                .cast(pl.Int64, strict=False)
                .ne(FORECAST_HORIZON_MIN)
                .fill_null(True)
                .sum()
            ).alias("invalid_rows")
        )
        .collect(engine="streaming")
        .item()
    )

    return {
        "check": "forecast_horizon_column",
        "status": "pass" if int(bad) == 0 else "fail",
        "details": f"invalid_rows={int(bad)}",
    }


def label_consistency_check(lf: pl.LazyFrame, fallback_threshold: float) -> dict:
    schema = set(lf.collect_schema().names())
    if REGRESSION_TARGET not in schema or CLASSIFICATION_TARGET not in schema:
        return {
            "check": "label_consistency_cls_vs_reg",
            "status": "warn",
            "details": "classification or regression target missing",
        }

    tmp = (
        lf.with_columns(
            pl.col(REGRESSION_TARGET).cast(pl.Float64, strict=False).alias("_reg"),
            pl.col(CLASSIFICATION_TARGET).cast(pl.Boolean, strict=False).alias("_cls"),
        )
        .with_columns((pl.col("_reg") >= fallback_threshold).alias("_expected"))
        .with_columns(
            (
                pl.col("_reg").is_not_null()
                & pl.col("_cls").is_not_null()
            ).alias("_comparable")
        )
    )

    result = (
        tmp.select(
            pl.col("_comparable").sum().alias("comparable_rows"),
            (
                (pl.col("_cls") != pl.col("_expected")) & pl.col("_comparable")
            ).sum().alias("mismatches"),
        )
        .collect(engine="streaming")
        .to_dicts()[0]
    )

    mismatches = int(result["mismatches"])
    comparable_rows = int(result["comparable_rows"])

    return {
        "check": "label_consistency_cls_vs_reg",
        "status": "pass" if mismatches == 0 else "fail",
        "details": f"comparable_rows={comparable_rows}, mismatches={mismatches}",
    }


def lag_rolling_check(lf: pl.LazyFrame) -> dict:
    schema = lf.collect_schema().names()
    lag_cols = [c for c in schema if re.search(r"_lag\d+m$", c)]
    roll_cols = [c for c in schema if re.search(r"_roll(mean|std|min|max|absmax)_\d+m$", c)]

    materialized = lf.select(["station", "timestamp"] + lag_cols + roll_cols).collect(engine="streaming").to_pandas()
    problems: list[str] = []

    for col in lag_cols:
        m = re.search(r"_lag(\d+)m$", col)
        if not m:
            continue
        lag = int(m.group(1))
        probe = materialized.groupby("station")[col].apply(lambda s: s.head(lag).notna().sum())
        bad = int((probe > 0).sum())
        if bad > 0:
            problems.append(f"{col}:stations_with_nonnull_in_first_{lag}={bad}")

    for col in roll_cols:
        first_nonnull = int(materialized.groupby("station")[col].nth(0).notna().sum())
        if first_nonnull > 0:
            problems.append(f"{col}:first_row_nonnull_stations={first_nonnull}")

    return {
        "check": "lag_rolling_past_only_heuristic",
        "status": "pass" if not problems else "warn",
        "details": " | ".join(problems) if problems else "no obvious future/centered behavior detected",
    }


def suspicious_column_name_check(lf: pl.LazyFrame) -> dict:
    schema = lf.collect_schema().names()
    bad_hits: list[str] = []

    for col in schema:
        low = col.lower()
        if any(tok in low for tok in ["future", "lead", "t_plus", "target"]):
            if col not in ALLOWED_TARGET_COLS:
                bad_hits.append(col)
        if "center" in low and "roll" in low:
            bad_hits.append(col)

    bad_hits = sorted(set(bad_hits))
    return {
        "check": "suspicious_column_names",
        "status": "pass" if not bad_hits else "warn",
        "details": ",".join(bad_hits) if bad_hits else "none",
    }


def feature_missingness_summary(lf: pl.LazyFrame) -> pl.DataFrame:
    schema = lf.collect_schema().names()
    source_map = {
        "omni": ["bz_", "by_", "bx_", "bt_", "speed_", "flow_", "proton_", "newell_", "ey_", "omni_"],
        "goes_xrs": ["xrs_", "xrsa_", "xrsb_"],
        "goes_mag": ["gmag_", "mag_"],
        "swarm": ["swarm_"],
        "supermag": ["db", "gic_proxy", "abs_dbdt", "horizontal_perturbation"],
        "time_context": ["ut_", "doy_", "mlt_", "time_since_"],
    }

    parts: list[pl.DataFrame] = []
    for group, prefixes in source_map.items():
        cols = [c for c in schema if any(c.startswith(p) for p in prefixes)]
        if not cols:
            continue

        miss_exprs = [pl.col(c).is_null().cast(pl.Float64) for c in cols]
        group_df = (
            lf.group_by(["station", "month"])
            .agg([
                pl.len().alias("rows"),
                pl.mean_horizontal(*miss_exprs).mean().alias("mean_missing_frac"),
            ])
            .with_columns(
                pl.lit(group).alias("source_group"),
                pl.lit(len(cols)).alias("n_columns"),
            )
            .select(["station", "month", "source_group", "n_columns", "mean_missing_frac"])
            .collect(engine="streaming")
        )
        parts.append(group_df)

    if not parts:
        return pl.DataFrame(
            schema={
                "station": pl.Utf8,
                "month": pl.Utf8,
                "source_group": pl.Utf8,
                "n_columns": pl.Int64,
                "mean_missing_frac": pl.Float64,
            }
        )

    return pl.concat(parts, how="vertical").sort(["source_group", "station", "month"])


def event_rate_tables(lf: pl.LazyFrame, fallback_threshold: float) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    schema = set(lf.collect_schema().names())

    if CLASSIFICATION_TARGET in schema:
        event_expr = pl.col(CLASSIFICATION_TARGET).cast(pl.Float64, strict=False).alias("is_event")
    else:
        event_expr = (pl.col(REGRESSION_TARGET).cast(pl.Float64, strict=False) >= fallback_threshold).cast(pl.Float64).alias("is_event")

    tmp = lf.with_columns(event_expr)

    station_month = (
        tmp.group_by(["station", "month"])
        .agg(pl.len().alias("rows"), pl.col("is_event").mean().alias("event_rate"))
        .sort(["station", "month"])
        .collect(engine="streaming")
    )
    by_month = (
        tmp.group_by("month")
        .agg(pl.len().alias("rows"), pl.col("is_event").mean().alias("event_rate"))
        .sort("month")
        .collect(engine="streaming")
    )
    by_station = (
        tmp.group_by("station")
        .agg(pl.len().alias("rows"), pl.col("is_event").mean().alias("event_rate"))
        .sort("station")
        .collect(engine="streaming")
    )
    return station_month, by_month, by_station


def target_distribution_summary(lf: pl.LazyFrame) -> pl.DataFrame:
    schema = set(lf.collect_schema().names())
    cols = [c for c in [REGRESSION_TARGET, "gic_proxy", "abs_dbdt_nt_per_min"] if c in schema]

    rows = []
    for col in cols:
        row = (
            lf.select(
                pl.col(col).cast(pl.Float64, strict=False).count().alias("count"),
                pl.col(col).cast(pl.Float64, strict=False).is_null().mean().alias("missing_frac"),
                pl.col(col).cast(pl.Float64, strict=False).mean().alias("mean"),
                pl.col(col).cast(pl.Float64, strict=False).std().alias("std"),
                pl.col(col).cast(pl.Float64, strict=False).quantile(0.50).alias("p50"),
                pl.col(col).cast(pl.Float64, strict=False).quantile(0.90).alias("p90"),
                pl.col(col).cast(pl.Float64, strict=False).quantile(0.95).alias("p95"),
                pl.col(col).cast(pl.Float64, strict=False).quantile(0.99).alias("p99"),
                pl.col(col).cast(pl.Float64, strict=False).max().alias("max"),
            )
            .collect(engine="streaming")
            .to_dicts()[0]
        )
        row["column"] = col
        rows.append(row)

    if not rows:
        return pl.DataFrame()

    return pl.DataFrame(rows).select(
        ["column", "count", "missing_frac", "mean", "std", "p50", "p90", "p95", "p99", "max"]
    )


def candidate_split_summary(lf: pl.LazyFrame, fallback_threshold: float) -> pl.DataFrame:
    schema = set(lf.collect_schema().names())
    if CLASSIFICATION_TARGET in schema:
        event_expr = pl.col(CLASSIFICATION_TARGET).cast(pl.Float64, strict=False).alias("is_event")
    else:
        event_expr = (pl.col(REGRESSION_TARGET).cast(pl.Float64, strict=False) >= fallback_threshold).cast(pl.Float64).alias("is_event")

    yearly = (
        lf.with_columns(event_expr)
        .group_by("year")
        .agg(
            pl.len().alias("rows"),
            pl.col("station").n_unique().alias("n_stations"),
            pl.col("is_event").mean().alias("event_rate"),
            pl.col(REGRESSION_TARGET).cast(pl.Float64, strict=False).mean().alias("target_mean"),
            pl.col(REGRESSION_TARGET).cast(pl.Float64, strict=False).quantile(0.95).alias("target_p95"),
            pl.col("timestamp").min().alias("min_time"),
            pl.col("timestamp").max().alias("max_time"),
        )
        .sort("year")
        .collect(engine="streaming")
    )

    if yearly.is_empty():
        return yearly.with_columns(pl.lit("insufficient_history").alias("suggested_split"))

    years = yearly["year"].drop_nulls().to_list()
    suggested = []
    for y in yearly["year"].to_list():
        if y is None:
            suggested.append("insufficient_history")
        elif len(years) >= 3 and y == years[-1]:
            suggested.append("test")
        elif len(years) >= 3 and y == years[-2]:
            suggested.append("val")
        elif len(years) >= 2 and y == years[-1]:
            suggested.append("test")
        elif len(years) == 1:
            suggested.append("insufficient_history")
        else:
            suggested.append("train")

    return yearly.with_columns(pl.Series("suggested_split", suggested))


def plot_event_rate_by_month(by_month: pd.DataFrame, output_dir: Path) -> None:
    if by_month.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(by_month["month"], by_month["event_rate"], marker="o")
    ax.set_title("Event rate by month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Event rate")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "event_rate_by_month.png", dpi=200)
    plt.close(fig)


def plot_event_rate_by_station(by_station: pd.DataFrame, output_dir: Path) -> None:
    if by_station.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(by_station["station"], by_station["event_rate"])
    ax.set_title("Event rate by station")
    ax.set_xlabel("Station")
    ax.set_ylabel("Event rate")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(output_dir / "event_rate_by_station.png", dpi=200)
    plt.close(fig)


def plot_feature_missingness_heatmap(miss: pd.DataFrame, output_dir: Path) -> None:
    if miss.empty:
        return
    agg = (
        miss.groupby(["source_group", "month"], as_index=False)["mean_missing_frac"]
        .mean()
        .pivot(index="source_group", columns="month", values="mean_missing_frac")
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(max(10, len(agg.columns) * 0.45), max(4, len(agg) * 0.45)))
    im = ax.imshow(agg.values, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_title("Feature missingness heatmap (source group x month)")
    ax.set_yticks(range(len(agg.index)))
    ax.set_yticklabels(agg.index)
    ax.set_xticks(range(len(agg.columns)))
    ax.set_xticklabels(agg.columns, rotation=90)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean missing fraction")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_missingness_heatmap.png", dpi=200)
    plt.close(fig)


def plot_target_distribution(df: pd.DataFrame, output_dir: Path) -> None:
    if REGRESSION_TARGET not in df.columns:
        return
    s = pd.to_numeric(df[REGRESSION_TARGET], errors="coerce").dropna()
    if s.empty:
        return
    s = s.clip(lower=s.quantile(0.01), upper=s.quantile(0.999))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(s, bins=100)
    ax.set_title("y_gic_proxy_t_plus_60 distribution (clipped)")
    ax.set_xlabel("y_gic_proxy_t_plus_60")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "target_distribution.png", dpi=200)
    plt.close(fig)


def plot_split_timeline(split_summary: pd.DataFrame, output_dir: Path) -> None:
    if split_summary.empty:
        return
    color_map = {"train": "tab:blue", "val": "tab:orange", "test": "tab:red", "insufficient_history": "tab:gray"}
    fig, ax = plt.subplots(figsize=(10, 3.5))
    years = split_summary["year"].astype(str)
    colors = [color_map.get(s, "tab:gray") for s in split_summary["suggested_split"]]
    ax.bar(years, split_summary["rows"], color=colors)
    ax.set_title("Suggested split timeline by year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Rows")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(output_dir / "split_timeline.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = discover_files(args.input_root, args.months)
    lf = scan_features(files)

    dupes, dupes_check = duplicate_key_check(lf)
    horizon_check = exact_target_horizon_check(lf)
    forecast_col_check = forecast_horizon_column_check(lf)
    label_check = label_consistency_check(lf, args.event_threshold)
    lagcheck = lag_rolling_check(lf)
    suspicious = suspicious_column_name_check(lf)

    split_summary_pl = candidate_split_summary(lf, args.event_threshold)
    split_summary = split_summary_pl.to_pandas()

    split_check = {
        "check": "candidate_split_coverage",
        "status": "pass" if (split_summary["suggested_split"] == "test").any() else "warn",
        "details": f"years={','.join(split_summary['year'].astype(str).tolist())}" if not split_summary.empty else "years=",
    }

    leakage_report = pd.DataFrame(
        [dupes_check, horizon_check, forecast_col_check, label_check, lagcheck, suspicious, split_check]
    )

    missingness_pl = feature_missingness_summary(lf)
    event_station_month_pl, event_by_month_pl, event_by_station_pl = event_rate_tables(lf, args.event_threshold)
    target_summary_pl = target_distribution_summary(lf)

    missingness = missingness_pl.to_pandas()
    event_station_month = event_station_month_pl.to_pandas()
    event_by_month = event_by_month_pl.to_pandas()
    event_by_station = event_by_station_pl.to_pandas()
    target_summary = target_summary_pl.to_pandas() if target_summary_pl.height > 0 else pd.DataFrame()

    missingness.to_csv(args.output_dir / "feature_missingness_summary.csv", index=False)
    event_station_month.to_csv(args.output_dir / "event_rate_by_station_month.csv", index=False)
    target_summary.to_csv(args.output_dir / "target_distribution_summary.csv", index=False)
    split_summary.to_csv(args.output_dir / "candidate_split_summary.csv", index=False)
    leakage_report.to_csv(args.output_dir / "leakage_check_report.csv", index=False)

    if not dupes.is_empty():
        dupes.write_csv(args.output_dir / "duplicate_station_timestamp_rows.csv")

    plot_event_rate_by_month(event_by_month, args.output_dir)
    plot_event_rate_by_station(event_by_station, args.output_dir)
    plot_feature_missingness_heatmap(missingness, args.output_dir)
    full_df_for_plot = lf.select(["timestamp", "station", REGRESSION_TARGET]).collect(engine="streaming").to_pandas()
    plot_target_distribution(full_df_for_plot, args.output_dir)
    plot_split_timeline(split_summary, args.output_dir)

    summary = (
        lf.select(
            pl.len().alias("rows"),
            pl.col("station").n_unique().alias("stations"),
            pl.col("timestamp").min().alias("min_time"),
            pl.col("timestamp").max().alias("max_time"),
        )
        .collect(engine="streaming")
        .to_dicts()[0]
    )

    print(f"Loaded rows: {summary['rows']:,}")
    print(f"Stations: {summary['stations']:,}")
    print(f"Time span: {summary['min_time']} -> {summary['max_time']}")
    print(f"Leakage checks written to: {args.output_dir / 'leakage_check_report.csv'}")
    print(f"Output written to: {args.output_dir}")


if __name__ == "__main__":
    main()


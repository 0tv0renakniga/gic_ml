#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Avoid shadowing stdlib inspect when running this file directly.
THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR in sys.path:
    sys.path.remove(THIS_DIR)

import matplotlib.pyplot as plt
import pandas as pd


SOURCE_MISSING_COLS = [
    "omni_missing",
    "goes_xrs_missing",
    "goes_mag_missing",
    "swarm_missing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect fused station-time master parquet files.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/fused/station_time_master"),
        help="Directory containing fused monthly parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/figures/fused"),
        help="Directory for fused EDA outputs (CSVs + figures).",
    )
    parser.add_argument(
        "--event-threshold",
        type=float,
        default=2.0,
        help="Threshold on gic_proxy for event-rate summaries.",
    )
    return parser.parse_args()


def load_fused(input_dir: Path) -> pd.DataFrame:
    files = sorted(input_dir.rglob("station_time_master_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No fused parquet files found under {input_dir}")

    frames = [pd.read_parquet(path) for path in files]
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp", "station"]).copy()
    out["station"] = out["station"].astype(str).str.upper()
    out["month"] = out["timestamp"].dt.strftime("%Y-%m")
    out = out.sort_values(["station", "timestamp"]).reset_index(drop=True)
    return out


def duplicate_key_report(df: pd.DataFrame) -> pd.DataFrame:
    dupes = df[df.duplicated(subset=["station", "timestamp"], keep=False)].copy()
    if dupes.empty:
        return pd.DataFrame(
            [{"duplicate_rows": 0, "duplicate_keys": 0, "first_duplicate_ts": pd.NaT, "last_duplicate_ts": pd.NaT}]
        )
    keys = dupes[["station", "timestamp"]].drop_duplicates()
    return pd.DataFrame(
        [
            {
                "duplicate_rows": int(len(dupes)),
                "duplicate_keys": int(len(keys)),
                "first_duplicate_ts": dupes["timestamp"].min(),
                "last_duplicate_ts": dupes["timestamp"].max(),
            }
        ]
    )


def station_month_coverage(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["station", "month"], as_index=False)
        .agg(rows=("timestamp", "size"), min_time=("timestamp", "min"), max_time=("timestamp", "max"))
        .sort_values(["station", "month"])
        .reset_index(drop=True)
    )
    out["month_start"] = pd.to_datetime(out["month"] + "-01", utc=True)
    out["expected_rows"] = out["month_start"].dt.days_in_month * 24 * 60
    out["coverage_frac"] = out["rows"] / out["expected_rows"]
    out["row_diff"] = out["rows"] - out["expected_rows"]
    return out


def source_availability(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    available_cols = [c for c in SOURCE_MISSING_COLS if c in df.columns]
    for col in available_cols:
        src = col.replace("_missing", "")
        missing = df[col].astype("boolean")
        rows.append(
            {
                "source": src,
                "rows": int(len(df)),
                "missing_frac": float(missing.mean()),
                "available_frac": float((~missing).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("source").reset_index(drop=True)


def missingness_by_source_group(df: pd.DataFrame) -> pd.DataFrame:
    source_prefixes = {
        "omni": ["bt_", "bx_", "by_", "bz_", "speed_", "proton_", "flow_", "timeshift_", "percent_"],
        "goes_xrs": ["xrs_", "xrsa_", "xrsb_"],
        "goes_mag": ["gmag_", "mag_"],
        "swarm": ["swarm_"],
        "supermag": ["db", "gic_proxy", "abs_dbdt", "horizontal_perturbation"],
    }
    rows = []
    for source, prefixes in source_prefixes.items():
        cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
        if not cols:
            continue
        miss = df[cols].isna().mean().mean()
        rows.append({"source_group": source, "n_columns": len(cols), "mean_missing_frac": float(miss)})
    return pd.DataFrame(rows).sort_values("source_group").reset_index(drop=True)


def target_distribution(df: pd.DataFrame, event_threshold: float) -> pd.DataFrame:
    rows = []
    for col in ["gic_proxy", "abs_dbdt_nt_per_min", "horizontal_perturbation_nt"]:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "target_column": col,
                "count": int(s.count()),
                "missing_frac": float(s.isna().mean()),
                "mean": s.mean(),
                "std": s.std(),
                "p50": s.quantile(0.50),
                "p90": s.quantile(0.90),
                "p95": s.quantile(0.95),
                "p99": s.quantile(0.99),
                "max": s.max(),
                "event_threshold": event_threshold,
                "event_rate": float((s >= event_threshold).mean()),
            }
        )
    return pd.DataFrame(rows)


def event_rate_by_station_month(df: pd.DataFrame, event_threshold: float) -> pd.DataFrame:
    if "gic_proxy" not in df.columns:
        return pd.DataFrame(columns=["station", "month", "rows", "event_rate"])
    tmp = df.copy()
    tmp["is_event"] = pd.to_numeric(tmp["gic_proxy"], errors="coerce") >= event_threshold
    out = (
        tmp.groupby(["station", "month"], as_index=False)
        .agg(rows=("timestamp", "size"), event_rate=("is_event", "mean"))
        .sort_values(["station", "month"])
        .reset_index(drop=True)
    )
    return out


def plot_coverage_heatmap(coverage: pd.DataFrame, output_dir: Path) -> None:
    if coverage.empty:
        return
    pivot = coverage.pivot(index="station", columns="month", values="coverage_frac").sort_index()
    fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 0.45), max(4, len(pivot) * 0.35)))
    im = ax.imshow(pivot.values, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_title("Fused coverage fraction by station and month")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=90)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Coverage fraction")
    fig.tight_layout()
    fig.savefig(output_dir / "coverage_heatmap_station_month.png", dpi=200)
    plt.close(fig)


def plot_source_availability_timeseries(df: pd.DataFrame, output_dir: Path) -> None:
    cols = [c for c in SOURCE_MISSING_COLS if c in df.columns]
    if not cols:
        return
    monthly = df.groupby("month", as_index=False)[cols].mean().sort_values("month")
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in cols:
        label = col.replace("_missing", "")
        ax.plot(monthly["month"], 1.0 - monthly[col], marker="o", label=label)
    ax.set_title("Monthly source availability fraction")
    ax.set_xlabel("Month")
    ax.set_ylabel("Availability fraction")
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(axis="x", rotation=90)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "source_availability_timeseries.png", dpi=200)
    plt.close(fig)


def plot_target_distribution(df: pd.DataFrame, output_dir: Path) -> None:
    if "gic_proxy" not in df.columns:
        return
    s = pd.to_numeric(df["gic_proxy"], errors="coerce").dropna()
    if s.empty:
        return
    s = s.clip(lower=s.quantile(0.01), upper=s.quantile(0.999))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(s, bins=100)
    ax.set_title("gic_proxy distribution (clipped 0.1%-99.9%)")
    ax.set_xlabel("gic_proxy")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "target_distribution.png", dpi=200)
    plt.close(fig)


def plot_event_rate_heatmap(events: pd.DataFrame, output_dir: Path) -> None:
    if events.empty:
        return
    pivot = events.pivot(index="station", columns="month", values="event_rate").sort_index()
    fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 0.45), max(4, len(pivot) * 0.35)))
    im = ax.imshow(pivot.values, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax.set_title("Event rate by station and month")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=90)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Event rate")
    fig.tight_layout()
    fig.savefig(output_dir / "event_rate_station_month.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_fused(args.input_dir)
    dupes = duplicate_key_report(df)
    coverage = station_month_coverage(df)
    avail = source_availability(df)
    miss = missingness_by_source_group(df)
    target = target_distribution(df, args.event_threshold)
    events = event_rate_by_station_month(df, args.event_threshold)

    dupes.to_csv(args.output_dir / "duplicate_key_report.csv", index=False)
    coverage.to_csv(args.output_dir / "station_month_coverage.csv", index=False)
    avail.to_csv(args.output_dir / "source_availability_summary.csv", index=False)
    miss.to_csv(args.output_dir / "missingness_by_source.csv", index=False)
    target.to_csv(args.output_dir / "target_distribution_summary.csv", index=False)
    events.to_csv(args.output_dir / "event_rate_by_station_month.csv", index=False)

    plot_coverage_heatmap(coverage, args.output_dir)
    plot_source_availability_timeseries(df, args.output_dir)
    plot_target_distribution(df, args.output_dir)
    plot_event_rate_heatmap(events, args.output_dir)

    print(f"Loaded rows: {len(df):,}")
    print(f"Stations: {df['station'].nunique():,}")
    print(f"Time span: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Output written to: {args.output_dir}")


if __name__ == "__main__":
    main()

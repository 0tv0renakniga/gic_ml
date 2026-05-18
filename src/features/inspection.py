#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_INPUT_ROOT = Path("data/features/engineered")
DEFAULT_OUTPUT_DIR = Path("data/figures/features")

ALLOWED_TARGET_COLS = {
    "y_event_t_plus_60",
    "y_gic_proxy_t_plus_60",
    "target_time",
    "forecast_horizon_min",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect engineered feature tables for quality, leakage risk, and split suitability."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--months",
        nargs="*",
        default=None,
        help="Optional YYYYMM filters.",
    )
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


def load_features(files: list[Path]) -> pd.DataFrame:
    if not files:
        raise FileNotFoundError("No engineered feature parquet files found.")
    out = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    if "target_time" in out.columns:
        out["target_time"] = pd.to_datetime(out["target_time"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp", "station"]).copy()
    out["station"] = out["station"].astype(str).str.upper()
    out["month"] = out["timestamp"].dt.strftime("%Y-%m")
    out["year"] = out["timestamp"].dt.year.astype("Int16")
    out = out.sort_values(["station", "timestamp"]).reset_index(drop=True)
    return out


def derive_magnetic_lat_band(df: pd.DataFrame) -> pd.DataFrame:
    if "mcolat_deg" in df.columns:
        mlat = 90.0 - pd.to_numeric(df["mcolat_deg"], errors="coerce")
    elif "glat_deg" in df.columns:
        mlat = pd.to_numeric(df["glat_deg"], errors="coerce")
    else:
        mlat = pd.Series(np.nan, index=df.index)
    df["magnetic_lat_deg"] = mlat
    bins = [-90, -60, -30, 0, 30, 60, 90]
    labels = ["[-90,-60)", "[-60,-30)", "[-30,0)", "[0,30)", "[30,60)", "[60,90]"]
    df["magnetic_lat_band"] = pd.cut(df["magnetic_lat_deg"], bins=bins, labels=labels, include_lowest=True)
    return df


def duplicate_key_check(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dupes = df[df.duplicated(subset=["station", "timestamp"], keep=False)]
    report = {
        "check": "duplicate_station_timestamp",
        "status": "pass" if dupes.empty else "fail",
        "details": f"duplicate_rows={len(dupes)}",
    }
    return dupes, report


def target_time_check(df: pd.DataFrame) -> dict:
    if "target_time" not in df.columns:
        return {"check": "target_time_after_timestamp", "status": "fail", "details": "target_time missing"}
    bad = ~(df["target_time"] > df["timestamp"])
    return {
        "check": "target_time_after_timestamp",
        "status": "pass" if int(bad.sum()) == 0 else "fail",
        "details": f"invalid_rows={int(bad.sum())}",
    }


def lag_rolling_check(df: pd.DataFrame) -> dict:
    lag_cols = [c for c in df.columns if re.search(r"_lag\d+m$", c)]
    roll_cols = [c for c in df.columns if re.search(r"_roll(mean|std|min|max|absmax)_\d+m$", c)]
    problems = []

    for col in lag_cols:
        m = re.search(r"_lag(\d+)m$", col)
        if not m:
            continue
        lag = int(m.group(1))
        probe = df.groupby("station")[col].apply(lambda s: s.head(lag).notna().sum())
        bad = int((probe > 0).sum())
        if bad > 0:
            problems.append(f"{col}:stations_with_nonnull_in_first_{lag}={bad}")

    # Past-only rolling built from shifted history should be NaN at first row per station.
    for col in roll_cols:
        first_nonnull = df.groupby("station")[col].nth(0).notna().sum()
        if int(first_nonnull) > 0:
            problems.append(f"{col}:first_row_nonnull_stations={int(first_nonnull)}")

    return {
        "check": "lag_rolling_past_only_heuristic",
        "status": "pass" if not problems else "warn",
        "details": " | ".join(problems) if problems else "no obvious future/centered behavior detected",
    }


def suspicious_column_name_check(df: pd.DataFrame) -> dict:
    bad_hits = []
    for col in df.columns:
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


def feature_missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    source_map = {
        "omni": ["bz_", "by_", "bx_", "bt_", "speed_", "flow_", "proton_", "newell_", "ey_", "omni_"],
        "goes_xrs": ["xrs_", "xrsa_", "xrsb_"],
        "goes_mag": ["gmag_", "mag_"],
        "swarm": ["swarm_"],
        "supermag": ["db", "gic_proxy", "abs_dbdt", "horizontal_perturbation"],
        "time_context": ["ut_", "doy_", "mlt_", "time_since_"],
    }
    rows = []
    for group, prefixes in source_map.items():
        cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
        if not cols:
            continue
        for (station, month), g in df.groupby(["station", "month"]):
            mean_missing = float(g[cols].isna().mean().mean())
            rows.append(
                {
                    "station": station,
                    "month": month,
                    "source_group": group,
                    "n_columns": len(cols),
                    "mean_missing_frac": mean_missing,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["station", "month", "mean_missing_frac", "source_group", "n_columns"])
    return pd.DataFrame(rows).sort_values(["source_group", "station", "month"]).reset_index(drop=True)


def event_rate_tables(df: pd.DataFrame, fallback_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "y_event_t_plus_60" in df.columns:
        event = df["y_event_t_plus_60"].astype("boolean")
    else:
        event = (pd.to_numeric(df["y_gic_proxy_t_plus_60"], errors="coerce") >= fallback_threshold).astype("boolean")

    tmp = df.copy()
    tmp["is_event"] = event
    station_month = (
        tmp.groupby(["station", "month"], as_index=False)
        .agg(rows=("timestamp", "size"), event_rate=("is_event", "mean"))
        .sort_values(["station", "month"])
        .reset_index(drop=True)
    )
    by_month = (
        tmp.groupby("month", as_index=False)
        .agg(rows=("timestamp", "size"), event_rate=("is_event", "mean"))
        .sort_values("month")
        .reset_index(drop=True)
    )
    by_station = (
        tmp.groupby("station", as_index=False)
        .agg(rows=("timestamp", "size"), event_rate=("is_event", "mean"))
        .sort_values("station")
        .reset_index(drop=True)
    )
    return station_month, by_month, by_station


def target_distribution_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["y_gic_proxy_t_plus_60", "gic_proxy", "abs_dbdt_nt_per_min"] if c in df.columns]
    rows = []
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "column": col,
                "count": int(s.count()),
                "missing_frac": float(s.isna().mean()),
                "mean": s.mean(),
                "std": s.std(),
                "p50": s.quantile(0.50),
                "p90": s.quantile(0.90),
                "p95": s.quantile(0.95),
                "p99": s.quantile(0.99),
                "max": s.max(),
            }
        )
    return pd.DataFrame(rows)


def candidate_split_summary(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    if "y_event_t_plus_60" in tmp.columns:
        tmp["is_event"] = tmp["y_event_t_plus_60"].astype("boolean")
    else:
        tmp["is_event"] = pd.to_numeric(tmp["y_gic_proxy_t_plus_60"], errors="coerce") >= 2.0

    yearly = (
        tmp.groupby("year", as_index=False)
        .agg(
            rows=("timestamp", "size"),
            n_stations=("station", "nunique"),
            event_rate=("is_event", "mean"),
            target_mean=("y_gic_proxy_t_plus_60", "mean"),
            target_p95=("y_gic_proxy_t_plus_60", lambda s: pd.to_numeric(s, errors="coerce").quantile(0.95)),
            min_time=("timestamp", "min"),
            max_time=("timestamp", "max"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    years = yearly["year"].dropna().astype(int).tolist()
    yearly["suggested_split"] = "train"
    if len(years) >= 3:
        yearly.loc[yearly["year"] == years[-2], "suggested_split"] = "val"
        yearly.loc[yearly["year"] == years[-1], "suggested_split"] = "test"
    elif len(years) == 2:
        yearly.loc[yearly["year"] == years[-1], "suggested_split"] = "test"
    else:
        yearly["suggested_split"] = "insufficient_history"
    return yearly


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
    if "y_gic_proxy_t_plus_60" not in df.columns:
        return
    s = pd.to_numeric(df["y_gic_proxy_t_plus_60"], errors="coerce").dropna()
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
    df = load_features(files)
    df = derive_magnetic_lat_band(df)

    dupes, dupes_check = duplicate_key_check(df)
    tcheck = target_time_check(df)
    lagcheck = lag_rolling_check(df)
    suspicious = suspicious_column_name_check(df)
    split_summary = candidate_split_summary(df)
    split_check = {
        "check": "candidate_split_coverage",
        "status": "pass" if (split_summary["suggested_split"] == "test").any() else "warn",
        "details": f"years={','.join(split_summary['year'].astype(str).tolist())}",
    }
    leakage_report = pd.DataFrame([dupes_check, tcheck, lagcheck, suspicious, split_check])

    missingness = feature_missingness_summary(df)
    event_station_month, event_by_month, event_by_station = event_rate_tables(df, args.event_threshold)
    target_summary = target_distribution_summary(df)

    missingness.to_csv(args.output_dir / "feature_missingness_summary.csv", index=False)
    event_station_month.to_csv(args.output_dir / "event_rate_by_station_month.csv", index=False)
    target_summary.to_csv(args.output_dir / "target_distribution_summary.csv", index=False)
    split_summary.to_csv(args.output_dir / "candidate_split_summary.csv", index=False)
    leakage_report.to_csv(args.output_dir / "leakage_check_report.csv", index=False)

    if not dupes.empty:
        dupes.to_csv(args.output_dir / "duplicate_station_timestamp_rows.csv", index=False)

    plot_event_rate_by_month(event_by_month, args.output_dir)
    plot_event_rate_by_station(event_by_station, args.output_dir)
    plot_feature_missingness_heatmap(missingness, args.output_dir)
    plot_target_distribution(df, args.output_dir)
    plot_split_timeline(split_summary, args.output_dir)

    print(f"Loaded rows: {len(df):,}")
    print(f"Stations: {df['station'].nunique():,}")
    print(f"Time span: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Leakage checks written to: {args.output_dir / 'leakage_check_report.csv'}")
    print(f"Output written to: {args.output_dir}")


if __name__ == "__main__":
    main()

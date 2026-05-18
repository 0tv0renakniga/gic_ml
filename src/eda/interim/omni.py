#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import pandas as pd


OMNI_FILL_VALUES = {
    "IMF Spacecraft ID": 99,
    "Plasma Spacecraft ID": 99,
    "# of points in IMF averages": 999,
    "# of points in Plasma averages": 999,
    "Percent of Interpolation": 999,
    "Timeshift": 999999,
    "Time btwn observations,sec": 999999,
    "Field magnitude average, nT": 9999.99,
    "BX, nT (GSE, GSM)": 9999.99,
    "BY, nT (GSM)": 9999.99,
    "BZ, nT (GSM)": 9999.99,
    "Speed, km/s": 99999.9,
    "Vx Velocity,km/s": 99999.9,
    "Vy Velocity, km/s": 99999.9,
    "Vz Velocity, km/s": 99999.9,
    "Proton Density, n/cc": 999.99,
    "Proton Temperature, K": 9999999.0,
    "Flow pressure, nPa": 99.99,
}

COLUMN_NAME_MAP = {
    "IMF Spacecraft ID": "imf_spacecraft_id",
    "Plasma Spacecraft ID": "plasma_spacecraft_id",
    "# of points in IMF averages": "n_points_imf_avg",
    "# of points in Plasma averages": "n_points_plasma_avg",
    "Percent of Interpolation": "percent_interpolation",
    "Timeshift": "timeshift_sec",
    "Time btwn observations,sec": "time_between_obs_sec",
    "Field magnitude average, nT": "bt_nT",
    "BX, nT (GSE, GSM)": "bx_gse_gsm_nT",
    "BY, nT (GSM)": "by_gsm_nT",
    "BZ, nT (GSM)": "bz_gsm_nT",
    "Speed, km/s": "speed_km_s",
    "Vx Velocity,km/s": "vx_gse_km_s",
    "Vy Velocity, km/s": "vy_gse_km_s",
    "Vz Velocity, km/s": "vz_gse_km_s",
    "Proton Density, n/cc": "proton_density_n_cc",
    "Proton Temperature, K": "proton_temperature_K",
    "Flow pressure, nPa": "flow_pressure_nPa",
}

NUMERIC_COLS = list(COLUMN_NAME_MAP.values())

PLOT_COLS = [
    "bz_gsm_nT",
    "bt_nT",
    "speed_km_s",
    "proton_density_n_cc",
    "flow_pressure_nPa",
    "timeshift_sec",
]


def load_all_parquets(interim_dir: Path) -> pd.DataFrame:
    files = sorted(interim_dir.glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {interim_dir}")

    dfs = []
    for path in files:
        df = pd.read_parquet(path)
        df["source_file"] = path.name
        df["source_year_dir"] = path.parent.name
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["month"] = out["datetime"].dt.to_period("M").astype(str)
    out["year_month"] = out["datetime"].dt.strftime("%Y%m")
    return out.sort_values("datetime").reset_index(drop=True)


def ensure_dirs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def expected_rows_by_month(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.groupby("month", as_index=False)
        .agg(
            rows=("datetime", "size"),
            min_datetime=("datetime", "min"),
            max_datetime=("datetime", "max"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    monthly["month_start"] = pd.to_datetime(monthly["month"] + "-01")
    monthly["expected_rows"] = monthly["month_start"].dt.days_in_month * 24 * 60
    monthly["row_diff"] = monthly["rows"] - monthly["expected_rows"]
    monthly["coverage_frac"] = monthly["rows"] / monthly["expected_rows"]
    return monthly[
        [
            "month",
            "rows",
            "expected_rows",
            "row_diff",
            "coverage_frac",
            "min_datetime",
            "max_datetime",
        ]
    ]


def timestamp_gaps(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df[["datetime"]].drop_duplicates().sort_values("datetime").copy()
    tmp["delta_min"] = tmp["datetime"].diff().dt.total_seconds() / 60.0
    return tmp[tmp["delta_min"].notna()].reset_index(drop=True)


def fill_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for original_name, fill_value in OMNI_FILL_VALUES.items():
        col = COLUMN_NAME_MAP[original_name]
        s = pd.to_numeric(df[col], errors="coerce")
        fill_mask = s == fill_value
        rows.append(
            {
                "original_name": original_name,
                "column": col,
                "fill_value": fill_value,
                "n_rows": int(len(s)),
                "n_fill": int(fill_mask.sum()),
                "fill_frac": float(fill_mask.mean()),
                "n_na_actual": int(s.isna().sum()),
                "min_raw": s.min(),
                "median_raw": s.median(),
                "max_raw": s.max(),
            }
        )
    return pd.DataFrame(rows).sort_values("column").reset_index(drop=True)


def numeric_summary_excluding_fill(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for original_name, fill_value in OMNI_FILL_VALUES.items():
        col = COLUMN_NAME_MAP[original_name]
        s = pd.to_numeric(df[col], errors="coerce").copy()
        s = s.mask(s == fill_value)

        rows.append(
            {
                "original_name": original_name,
                "column": col,
                "count_non_fill": int(s.count()),
                "mean_non_fill": s.mean(),
                "std_non_fill": s.std(),
                "min_non_fill": s.min(),
                "p01_non_fill": s.quantile(0.01),
                "p05_non_fill": s.quantile(0.05),
                "p50_non_fill": s.quantile(0.50),
                "p95_non_fill": s.quantile(0.95),
                "p99_non_fill": s.quantile(0.99),
                "max_non_fill": s.max(),
            }
        )
    return pd.DataFrame(rows).sort_values("column").reset_index(drop=True)


def monthly_fill_summary(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for original_name, fill_value in OMNI_FILL_VALUES.items():
        col = COLUMN_NAME_MAP[original_name]
        tmp = df[["month", col]].copy()
        tmp["is_fill"] = pd.to_numeric(tmp[col], errors="coerce") == fill_value
        out = (
            tmp.groupby("month", as_index=False)
            .agg(
                rows=(col, "size"),
                n_fill=("is_fill", "sum"),
            )
            .sort_values("month")
            .reset_index(drop=True)
        )
        out["fill_frac"] = out["n_fill"] / out["rows"]
        out["column"] = col
        out["original_name"] = original_name
        parts.append(out)

    return pd.concat(parts, ignore_index=True)


def monthly_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    for original_name, fill_value in OMNI_FILL_VALUES.items():
        col = COLUMN_NAME_MAP[original_name]
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce").mask(
            pd.to_numeric(tmp[col], errors="coerce") == fill_value
        )

    out = (
        tmp.groupby("month", as_index=False)
        .agg(
            rows=("datetime", "size"),
            bz_mean=("bz_gsm_nT", "mean"),
            bz_std=("bz_gsm_nT", "std"),
            bt_mean=("bt_nT", "mean"),
            speed_mean=("speed_km_s", "mean"),
            density_mean=("proton_density_n_cc", "mean"),
            pressure_mean=("flow_pressure_nPa", "mean"),
            interp_mean=("percent_interpolation", "mean"),
            timeshift_median=("timeshift_sec", "median"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    return out


def plot_monthly_rows(monthly_rows: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(monthly_rows["month"], monthly_rows["rows"], marker="o", label="Observed")
    ax.plot(
        monthly_rows["month"],
        monthly_rows["expected_rows"],
        linestyle="--",
        label="Expected",
    )
    ax.set_title("OMNI monthly row counts")
    ax.set_ylabel("Rows")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=90)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_row_counts.png", dpi=200)
    plt.close(fig)


def plot_gap_histogram(gaps: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gaps["delta_min"].clip(upper=60), bins=60)
    ax.set_title("Histogram of timestamp gaps (minutes, clipped at 60)")
    ax.set_xlabel("Gap in minutes")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "timestamp_gap_histogram.png", dpi=200)
    plt.close(fig)


def plot_monthly_key_variables(monthly_stats: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()

    plot_specs = [
        ("bz_mean", "Monthly mean Bz GSM (nT)"),
        ("bt_mean", "Monthly mean |B| (nT)"),
        ("speed_mean", "Monthly mean speed (km/s)"),
        ("density_mean", "Monthly mean proton density (n/cc)"),
        ("pressure_mean", "Monthly mean flow pressure (nPa)"),
        ("interp_mean", "Monthly mean percent interpolation"),
    ]

    for ax, (col, title) in zip(axes, plot_specs):
        ax.plot(monthly_stats["month"], monthly_stats[col], marker="o")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=90)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "monthly_key_variable_summary.png", dpi=200)
    plt.close(fig)


def plot_fill_fraction_heatmap(monthly_fill: pd.DataFrame, output_dir: Path) -> None:
    pivot = monthly_fill.pivot(index="column", columns="month", values="fill_frac")
    fig, ax = plt.subplots(figsize=(16, 8))
    im = ax.imshow(pivot.values, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=90)
    ax.set_title("OMNI fill-value fraction by month and column")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Fill fraction")
    fig.tight_layout()
    fig.savefig(output_dir / "fill_fraction_heatmap.png", dpi=200)
    plt.close(fig)


def plot_distributions_excluding_fill(df: pd.DataFrame, output_dir: Path) -> None:
    tmp = df.copy()
    for original_name, fill_value in OMNI_FILL_VALUES.items():
        col = COLUMN_NAME_MAP[original_name]
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce").mask(
            pd.to_numeric(tmp[col], errors="coerce") == fill_value
        )

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, PLOT_COLS):
        s = pd.to_numeric(tmp[col], errors="coerce").dropna()
        if len(s) == 0:
            ax.set_title(f"{col} (no non-fill values)")
            continue
        q_low = s.quantile(0.01)
        q_high = s.quantile(0.99)
        s_clip = s.clip(lower=q_low, upper=q_high)
        ax.hist(s_clip, bins=80)
        ax.set_title(f"{col} distribution (fill removed, 1st–99th pct clipped)")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "key_variable_distributions_non_fill.png", dpi=200)
    plt.close(fig)


def save_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    monthly_rows = expected_rows_by_month(df)
    gaps = timestamp_gaps(df)
    fill_summary = fill_value_summary(df)
    numeric_summary = numeric_summary_excluding_fill(df)
    monthly_stats = monthly_feature_summary(df)
    monthly_fill = monthly_fill_summary(df)

    monthly_rows.to_csv(output_dir / "monthly_row_counts.csv", index=False)
    gaps.to_csv(output_dir / "timestamp_gaps.csv", index=False)
    fill_summary.to_csv(output_dir / "fill_value_summary.csv", index=False)
    numeric_summary.to_csv(output_dir / "numeric_summary_non_fill.csv", index=False)
    monthly_stats.to_csv(output_dir / "monthly_feature_summary.csv", index=False)
    monthly_fill.to_csv(output_dir / "monthly_fill_summary.csv", index=False)

    plot_monthly_rows(monthly_rows, output_dir)
    plot_gap_histogram(gaps, output_dir)
    plot_monthly_key_variables(monthly_stats, output_dir)
    plot_fill_fraction_heatmap(monthly_fill, output_dir)
    plot_distributions_excluding_fill(df, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA for interim OMNI parquet files.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/interim/omni"),
        help="Directory containing yearly subdirectories of OMNI parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/figures/eda/interim/omni"),
        help="Directory for EDA figures and summary CSVs",
    )
    args = parser.parse_args()

    ensure_dirs(args.output_dir)
    df = load_all_parquets(args.input_dir)
    save_outputs(df, args.output_dir)

    print(f"Loaded rows: {len(df):,}")
    print(f"Time span: {df['datetime'].min()} -> {df['datetime'].max()}")
    print(f"Output written to: {args.output_dir}")


if __name__ == "__main__":
    main()

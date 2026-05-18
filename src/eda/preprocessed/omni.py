#!/usr/bin/env python3
"""
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/omni`
* **Expected Output:** `data/figures/eda/preprocessed/omni`
* **EDA TODO**
* Confirm OMNI preprocessed output exists
* Check 1-minute cadence coverage
* Verify known fill values were masked
* Summarize missingness for IMF and plasma variables
* Plot key variables:
	* `bz_gsm_nT`
	* `bt_nT`
	* `speed_km_s`
	* `proton_density_n_cc`
	* `flow_pressure_nPa`
"""
#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import math

import matplotlib.pyplot as plt
import pandas as pd


KEY_VARS = [
    "bz_gsm_nT",
    "bt_nT",
    "speed_km_s",
    "proton_density_n_cc",
    "flow_pressure_nPa",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EDA for preprocessed OMNI parquet files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/preprocessed/omni"),
        help="Directory containing yearly subdirectories of preprocessed OMNI parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/figures/eda/preprocessed/omni"),
        help="Directory for EDA figures and summary CSVs.",
    )
    return parser.parse_args()


def find_files(input_dir: Path) -> list[Path]:
    files = sorted(input_dir.glob("*/omni_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No preprocessed OMNI parquet files found under {input_dir}")
    return files


def load_all(files: list[Path]) -> pd.DataFrame:
    frames = []
    for path in files:
        df = pd.read_parquet(path)
        df["source_file"] = path.name
        df["source_year_dir"] = path.parent.name
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp"]).copy()
    out["yearmonth"] = out["timestamp"].dt.strftime("%Y%m")
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def monthly_row_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for yearmonth, group in df.groupby("yearmonth", sort=True):
        ts = group["timestamp"].drop_duplicates().sort_values()
        if ts.empty:
            continue

        start = ts.iloc[0]
        end = ts.iloc[-1]
        expected = len(pd.date_range(start=start, end=end, freq="1min", tz="UTC"))
        observed = len(ts)

        rows.append(
            {
                "yearmonth": yearmonth,
                "start": start,
                "end": end,
                "observed_rows": observed,
                "expected_rows": expected,
                "row_diff": observed - expected,
                "coverage_fraction": observed / expected if expected else math.nan,
                "duplicate_timestamp_rows": int(group.duplicated(subset=["timestamp"]).sum()),
            }
        )

    return pd.DataFrame(rows)


def timestamp_gaps(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"].drop_duplicates().sort_values().reset_index(drop=True)
    if len(ts) < 2:
        return pd.DataFrame(columns=["timestamp", "prev_timestamp", "gap_minutes"])

    prev = ts.shift(1)
    gaps = (ts - prev).dt.total_seconds() / 60.0

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "prev_timestamp": prev,
            "gap_minutes": gaps,
        }
    )
    return out[out["gap_minutes"] > 1].reset_index(drop=True)


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for yearmonth, group in df.groupby("yearmonth", sort=True):
        row = {"yearmonth": yearmonth, "n_rows": len(group)}

        for col in KEY_VARS:
            if col in group.columns:
                row[f"{col}_missing_frac"] = group[col].isna().mean()

        for col in [
            "imf_valid",
            "plasma_valid",
            "velocity_vector_valid",
            "timeshift_valid",
            "low_interpolation",
        ]:
            if col in group.columns:
                row[f"{col}_true_frac"] = group[col].fillna(False).astype(bool).mean()

        rows.append(row)

    return pd.DataFrame(rows)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in KEY_VARS:
        if col not in df.columns:
            continue

        s = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "column": col,
                "non_null": int(s.notna().sum()),
                "null_frac": float(s.isna().mean()),
                "min": s.min(),
                "median": s.median(),
                "max": s.max(),
                "mean": s.mean(),
                "std": s.std(),
            }
        )

    return pd.DataFrame(rows)


def save_monthly_rowcounts_plot(summary: pd.DataFrame, output_dir: Path) -> None:
    if summary.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(summary["yearmonth"], summary["observed_rows"], marker="o", label="Observed")
    ax.plot(summary["yearmonth"], summary["expected_rows"], marker="o", label="Expected")
    ax.set_title("OMNI preprocessed monthly row counts")
    ax.set_ylabel("Rows")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=90)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_rowcounts.png", dpi=150)
    plt.close(fig)


def save_gap_histogram(gaps: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    if gaps.empty:
        ax.text(0.5, 0.5, "No gaps > 1 minute", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.hist(gaps["gap_minutes"], bins=30)
        ax.set_xlabel("Gap length (minutes)")
        ax.set_ylabel("Count")
        ax.set_title("OMNI timestamp gaps > 1 minute")

    fig.tight_layout()
    fig.savefig(output_dir / "timestamp_gap_histogram.png", dpi=150)
    plt.close(fig)


def save_missingness_plot(summary: pd.DataFrame, output_dir: Path) -> None:
    cols = [c for c in summary.columns if c.endswith("_missing_frac")]
    if summary.empty or not cols:
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    for col in cols:
        ax.plot(
            summary["yearmonth"],
            summary[col],
            marker="o",
            label=col.replace("_missing_frac", ""),
        )

    ax.set_title("OMNI monthly missingness by variable")
    ax.set_ylabel("Missing fraction")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=90)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_missingness.png", dpi=150)
    plt.close(fig)


def save_key_variable_summary(df: pd.DataFrame, output_dir: Path) -> None:
    present = [c for c in KEY_VARS if c in df.columns]
    if not present or df.empty:
        return

    monthly = df.groupby("yearmonth", sort=True)[present].median(numeric_only=True).reset_index()

    fig, axes = plt.subplots(len(present), 1, figsize=(11, 2.8 * len(present)), sharex=True)
    if len(present) == 1:
        axes = [axes]

    for ax, col in zip(axes, present):
        ax.plot(monthly["yearmonth"], monthly[col], marker="o")
        ax.set_title(f"Monthly median {col}")
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=90)

    axes[-1].set_xlabel("Month")
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_key_variable_summary.png", dpi=150)
    plt.close(fig)


def save_distributions(df: pd.DataFrame, output_dir: Path) -> None:
    present = [c for c in KEY_VARS if c in df.columns]
    if not present or df.empty:
        return

    fig, axes = plt.subplots(len(present), 1, figsize=(8, 2.8 * len(present)))
    if len(present) == 1:
        axes = [axes]

    for ax, col in zip(axes, present):
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            ax.text(0.5, 0.5, f"No valid data for {col}", ha="center", va="center")
            ax.set_axis_off()
            continue

        ax.hist(s, bins=50)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(output_dir / "key_variable_distributions.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = find_files(args.input_dir)
    df = load_all(files)

    row_summary = monthly_row_summary(df)
    gap_table = timestamp_gaps(df)
    missingness = missingness_summary(df)
    numeric = numeric_summary(df)

    row_summary.to_csv(args.output_dir / "monthly_row_summary.csv", index=False)
    gap_table.to_csv(args.output_dir / "timestamp_gaps.csv", index=False)
    missingness.to_csv(args.output_dir / "missingness_summary.csv", index=False)
    numeric.to_csv(args.output_dir / "numeric_summary.csv", index=False)

    save_monthly_rowcounts_plot(row_summary, args.output_dir)
    save_gap_histogram(gap_table, args.output_dir)
    save_missingness_plot(missingness, args.output_dir)
    save_key_variable_summary(df, args.output_dir)
    save_distributions(df, args.output_dir)

    print(f"EDA complete -> {args.output_dir}")


if __name__ == "__main__":
    main()

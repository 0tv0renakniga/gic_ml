#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path("data/interim/goes_xrs")
DEFAULT_FIG_ROOT = Path("data/figures/eda/interim/goes_xrs")


def expected_rows_from_bounds(ts: pd.Series) -> int:
    if ts.empty:
        return 0
    start = ts.min().floor("min")
    end = ts.max().floor("min")
    return int((end - start).total_seconds() / 60) + 1


def summarize_file(path: Path) -> dict:
    df = pd.read_parquet(path)
    df = df.sort_values("timestamp").reset_index(drop=True)

    ts = pd.to_datetime(df["timestamp"])
    dupes = int(ts.duplicated().sum())
    expected_rows = expected_rows_from_bounds(ts)

    sat_id = "unknown"
    if "sat_id" in df.columns:
        sat_id = df["sat_id"].iloc[0]
    elif "satellite" in df.columns:
        sat_id = df["satellite"].iloc[0]

    summary = {
        "file": str(path),
        "sat_id": sat_id,
        "rows": len(df),
        "expected_rows": expected_rows,
        "row_delta": len(df) - expected_rows,
        "duplicate_timestamps": dupes,
        "start": ts.min(),
        "end": ts.max(),
        "n_columns": df.shape[1],
        "source_file_type_nunique": df["source_file_type"].nunique() if "source_file_type" in df.columns else np.nan,
    }

    important_cols = [
        "xrsa_flux", "xrsb_flux",
        "xrsa_flag", "xrsb_flag",
        "xrsa_num", "xrsb_num",
        "xrsa_flux_electrons", "xrsb_flux_electrons",
        "electron_correction_flag",
    ]

    for col in important_cols:
        if col in df.columns:
            summary[f"{col}_null_frac"] = float(df[col].isna().mean())
            if pd.api.types.is_numeric_dtype(df[col]):
                non_null = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(non_null) > 0:
                    summary[f"{col}_min"] = float(non_null.min())
                    summary[f"{col}_max"] = float(non_null.max())

    return summary


def print_null_fraction_report(df: pd.DataFrame, top_n: int = 25) -> None:
    null_frac = df.isna().mean().sort_values(ascending=False)
    null_frac = null_frac[null_frac > 0]
    if null_frac.empty:
        print("No columns with nulls.")
        return

    print("\nColumns with nulls:")
    print(null_frac.head(top_n).to_string())


def print_constant_columns(df: pd.DataFrame, top_n: int = 50) -> None:
    nunique = df.nunique(dropna=True).sort_values()
    constant = nunique[nunique <= 1]
    if constant.empty:
        print("No constant columns.")
        return

    print("\nConstant or single-valued columns:")
    print(constant.head(top_n).to_string())


def print_flag_summary(df: pd.DataFrame) -> None:
    flag_cols = [c for c in df.columns if "flag" in c]
    if not flag_cols:
        return

    print("\nFlag distributions:")
    for col in flag_cols[:12]:
        vc = df[col].value_counts(dropna=False).head(10)
        print(f"\n{col}")
        print(vc.to_string())


def print_count_summary(df: pd.DataFrame) -> None:
    count_cols = [c for c in df.columns if c.endswith("_num")]
    if not count_cols:
        return

    print("\nCount variable summary:")
    for col in count_cols[:10]:
        s = df[col]
        print(
            f"{col}: min={s.min(skipna=True)}, median={s.median(skipna=True)}, "
            f"max={s.max(skipna=True)}, null_frac={s.isna().mean():.4f}"
        )


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def save_flux_plot(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    cols = [c for c in ["xrsa_flux", "xrsb_flux"] if c in df.columns and df[c].notna().any()]
    if not cols:
        return

    fig, ax = plt.subplots(figsize=(13, 5))
    for col in cols:
        y = safe_numeric(df[col]).clip(lower=1e-12)
        ax.plot(df["timestamp"], y, linewidth=0.8, label=col)

    ax.set_title(f"{stem} XRS flux")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("W/m²")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}_flux.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_missingness_plot(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    null_frac = df.isna().mean().sort_values(ascending=False)
    null_frac = null_frac[null_frac > 0]
    if null_frac.empty:
        return

    fig, ax = plt.subplots(figsize=(11, max(4, min(12, len(null_frac) * 0.25))))
    ax.barh(null_frac.index[::-1], null_frac.values[::-1], color="tab:red", alpha=0.8)
    ax.set_title(f"{stem} null fraction by column")
    ax.set_xlabel("Null fraction")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}_null_fraction.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_flag_plot(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    flag_cols = [c for c in ["xrsa_flag", "xrsb_flag", "electron_correction_flag"] if c in df.columns and df[c].notna().any()]
    if not flag_cols:
        return

    n = len(flag_cols)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.5 * n), squeeze=False)
    axes = axes.flatten()

    for ax, col in zip(axes, flag_cols):
        vc = df[col].value_counts(dropna=False).sort_index().head(20)
        ax.bar(vc.index.astype(str), vc.values, color="tab:blue", alpha=0.8)
        ax.set_title(col)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle(f"{stem} flag distributions", y=0.995)
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}_flags.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_count_plot(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    count_cols = [c for c in ["xrsa_num", "xrsb_num"] if c in df.columns and df[c].notna().any()]
    if not count_cols:
        return

    n = len(count_cols)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.5 * n), squeeze=False)
    axes = axes.flatten()

    for ax, col in zip(axes, count_cols):
        vc = df[col].value_counts(dropna=False).sort_index()
        ax.bar(vc.index.astype(str), vc.values, color="tab:green", alpha=0.8)
        ax.set_title(col)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle(f"{stem} count distributions", y=0.995)
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}_counts.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_plots(df: pd.DataFrame, path: Path, fig_root: Path) -> None:
    if "sat_id" in df.columns:
        sat_id = df["sat_id"].iloc[0]
    elif "satellite" in df.columns:
        sat_id = df["satellite"].iloc[0]
    else:
        sat_id = "unknown"

    year = path.parent.name
    stem = path.stem
    outdir = fig_root / sat_id / year
    outdir.mkdir(parents=True, exist_ok=True)

    save_flux_plot(df, outdir, stem)
    save_missingness_plot(df, outdir, stem)
    save_flag_plot(df, outdir, stem)
    save_count_plot(df, outdir, stem)


def collect_files(root: Path, satellites: list[str] | None) -> list[Path]:
    files = sorted(root.rglob("*.parquet"))
    if satellites:
        sat_set = set(satellites)
        files = [p for p in files if p.parent.parent.name in sat_set]
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA for interim GOES XRS parquet files.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fig-root", type=Path, default=DEFAULT_FIG_ROOT)
    parser.add_argument("--satellites", nargs="*", default=None, help="Optional sat filters like goes15 goes16")
    parser.add_argument("--show-file-details", action="store_true")
    parser.add_argument("--make-plots", action="store_true")
    args = parser.parse_args()

    files = collect_files(args.root, args.satellites)
    if not files:
        print("No interim GOES XRS parquet files found.")
        return

    summaries = []
    for path in files:
        try:
            summaries.append(summarize_file(path))
        except Exception as e:
            print(f"failed summary for {path}: {e}")

    summary_df = pd.DataFrame(summaries)
    if not summary_df.empty:
        print("\n=== FILE-LEVEL SUMMARY ===")
        print(summary_df.to_string(index=False))

    for path in files:
        df = pd.read_parquet(path).sort_values("timestamp").reset_index(drop=True)

        if args.show_file_details:
            print(f"\n\n=== DETAIL: {path} ===")
            print(f"shape={df.shape}")
            print(f"timestamp range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
            print(f"duplicate timestamps: {df['timestamp'].duplicated().sum()}")
            print_null_fraction_report(df)
            print_constant_columns(df)
            print_flag_summary(df)
            print_count_summary(df)

        if args.make_plots:
            try:
                make_plots(df, path, args.fig_root)
                print(f"saved plots for {path}")
            except Exception as e:
                print(f"failed plotting for {path}: {e}")


if __name__ == "__main__":
    main()

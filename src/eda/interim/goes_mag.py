#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path("data/interim/goes_mag")
DEFAULT_FIG_ROOT = Path("data/figures/eda/interim/goes_mag")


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

    summary = {
        "file": str(path),
        "sat_id": df["sat_id"].iloc[0] if "sat_id" in df.columns else "unknown",
        "rows": len(df),
        "expected_rows": expected_rows,
        "row_delta": len(df) - expected_rows,
        "duplicate_timestamps": dupes,
        "start": ts.min(),
        "end": ts.max(),
        "n_columns": df.shape[1],
    }

    key_cols = [
        "b_total_nT",
        "num_points",
        "b_quality",
        "dqf",
        "quality",
        "method",
        "orbit_radius_m",
        "orbit_llr_geo_radius_m",
        "orbit_longitude_deg",
        "orbit_llr_geo_longitude_deg",
    ]

    for col in key_cols:
        if col in df.columns:
            summary[f"{col}_null_frac"] = float(df[col].isna().mean())
            non_null = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(non_null) > 0:
                summary[f"{col}_min"] = float(non_null.min())
                summary[f"{col}_max"] = float(non_null.max())

    vector_groups = {
        "b_epn": [c for c in df.columns if c.startswith("b_epn_")],
        "b_gse": [c for c in df.columns if c.startswith("b_gse_")],
        "b_gsm": [c for c in df.columns if c.startswith("b_gsm_")],
        "b_vdh": [c for c in df.columns if c.startswith("b_vdh_")],
        "b_eci": [c for c in df.columns if c.startswith("b_eci_")],
    }

    for name, cols in vector_groups.items():
        if cols:
            summary[f"{name}_all_null"] = bool(df[cols].isna().all().all())
            summary[f"{name}_mean_null_frac"] = float(df[cols].isna().mean().mean())

    return summary


def print_null_fraction_report(df: pd.DataFrame, top_n: int = 40) -> None:
    null_frac = df.isna().mean().sort_values(ascending=False)
    null_frac = null_frac[null_frac > 0]
    if null_frac.empty:
        print("No columns with nulls.")
        return

    print("\nColumns with nulls:")
    print(null_frac.head(top_n).to_string())


def print_all_null_columns(df: pd.DataFrame) -> None:
    all_null = [c for c in df.columns if df[c].isna().all()]
    if not all_null:
        print("No all-null columns.")
        return

    print("\nAll-null columns:")
    for col in all_null:
        print(col)


def print_constant_columns(df: pd.DataFrame, top_n: int = 50) -> None:
    nunique = df.nunique(dropna=True).sort_values()
    constant = nunique[nunique <= 1]
    if constant.empty:
        print("No constant columns.")
        return

    print("\nConstant or single-valued columns:")
    print(constant.head(top_n).to_string())


def print_quality_summary(df: pd.DataFrame) -> None:
    quality_cols = [c for c in df.columns if c in {"b_quality", "quality", "quality_ib", "quality_ob", "method", "dqf", "num_points"}]
    if not quality_cols:
        return

    print("\nQuality / method summary:")
    for col in quality_cols:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            vc = s.value_counts(dropna=False).head(10)
            print(f"\n{col}")
            print(vc.to_string())


def print_orbit_summary(df: pd.DataFrame) -> None:
    orbit_candidates = [
        "orbit_radius_m",
        "orbit_longitude_deg",
        "orbit_latitude_deg",
        "orbit_llr_geo_radius_m",
        "orbit_llr_geo_longitude_deg",
        "orbit_llr_geo_latitude_deg",
    ]
    present = [c for c in orbit_candidates if c in df.columns]
    if not present:
        return

    print("\nOrbit summary:")
    for col in present:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().any():
            print(
                f"{col}: min={s.min():.6g}, median={s.median():.6g}, "
                f"max={s.max():.6g}, null_frac={s.isna().mean():.4f}"
            )


def print_vector_presence(df: pd.DataFrame) -> None:
    groups = {}
    for prefix in [
        "b_epn_", "b_eci_", "b_gse_", "b_gsm_", "b_vdh_", "b_brf_",
        "b_ib_epn_", "b_ib_eci_", "b_ib_gse_", "b_ib_gsm_", "b_ib_vdh_", "b_ib_brf_",
        "b_ob_epn_", "b_ob_eci_", "b_ob_gse_", "b_ob_gsm_", "b_ob_vdh_", "b_ob_brf_",
        "b_ib_sensor_", "b_ob_sensor_", "b_epn_ib_sa_corrected_",
    ]:
        cols = [c for c in df.columns if c.startswith(prefix)]
        if cols:
            groups[prefix] = cols

    if not groups:
        return

    print("\nVector group nullness:")
    for prefix, cols in groups.items():
        null_frac = float(df[cols].isna().mean().mean())
        all_null = bool(df[cols].isna().all().all())
        print(f"{prefix}: n_cols={len(cols)}, mean_null_frac={null_frac:.4f}, all_null={all_null}")


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def save_time_series_plot(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    candidates = ["b_total_nT", "b_gsm_x", "b_vdh_x", "b_epn_x", "b_eci_x"]
    cols = [c for c in candidates if c in df.columns and df[c].notna().any()]
    if not cols:
        return

    fig, ax = plt.subplots(figsize=(13, 5))
    for col in cols[:3]:
        ax.plot(df["timestamp"], safe_numeric(df[col]), linewidth=0.8, label=col)

    ax.set_title(f"{stem} magnetic field time series")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("nT")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}_timeseries.png", dpi=160, bbox_inches="tight")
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


def save_quality_plot(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    quality_cols = [c for c in ["b_quality", "quality", "method", "num_points"] if c in df.columns and df[c].notna().any()]
    if not quality_cols:
        return

    n = len(quality_cols)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.5 * n), squeeze=False)
    axes = axes.flatten()

    for ax, col in zip(axes, quality_cols):
        vc = df[col].value_counts(dropna=False).sort_index()
        ax.bar(vc.index.astype(str), vc.values, color="tab:blue", alpha=0.8)
        ax.set_title(col)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle(f"{stem} quality/count distributions", y=0.995)
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}_quality.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_orbit_plot(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    lon_col = None
    rad_col = None

    for c in ["orbit_longitude_deg", "orbit_llr_geo_longitude_deg"]:
        if c in df.columns and df[c].notna().any():
            lon_col = c
            break

    for c in ["orbit_radius_m", "orbit_llr_geo_radius_m"]:
        if c in df.columns and df[c].notna().any():
            rad_col = c
            break

    if lon_col is None and rad_col is None:
        return

    nrows = 2 if lon_col and rad_col else 1
    fig, axes = plt.subplots(nrows, 1, figsize=(12, 4 * nrows), squeeze=False)
    axes = axes.flatten()
    idx = 0

    if lon_col:
        axes[idx].plot(df["timestamp"], safe_numeric(df[lon_col]), linewidth=0.8, color="tab:green")
        axes[idx].set_title(f"{lon_col}")
        axes[idx].set_ylabel("deg")
        axes[idx].grid(alpha=0.3)
        idx += 1

    if rad_col:
        rad = safe_numeric(df[rad_col])
        axes[idx].plot(df["timestamp"], rad, linewidth=0.8, color="tab:purple")
        axes[idx].set_title(f"{rad_col}")
        axes[idx].set_ylabel("m")
        axes[idx].grid(alpha=0.3)

    for ax in axes:
        ax.set_xlabel("Timestamp")

    fig.suptitle(f"{stem} orbit sanity plots", y=0.995)
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}_orbit.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_plots(df: pd.DataFrame, path: Path, fig_root: Path) -> None:
    sat_id = df["sat_id"].iloc[0] if "sat_id" in df.columns else "unknown"
    year = path.parent.name
    stem = path.stem
    outdir = fig_root / sat_id / year
    outdir.mkdir(parents=True, exist_ok=True)

    save_time_series_plot(df, outdir, stem)
    save_missingness_plot(df, outdir, stem)
    save_quality_plot(df, outdir, stem)
    save_orbit_plot(df, outdir, stem)


def collect_files(root: Path, satellites: list[str] | None) -> list[Path]:
    files = sorted(root.rglob("*.parquet"))
    if satellites:
        sat_set = set(satellites)
        files = [p for p in files if p.parent.parent.name in sat_set]
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA for interim GOES MAG parquet files.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fig-root", type=Path, default=DEFAULT_FIG_ROOT)
    parser.add_argument("--satellites", nargs="*", default=None, help="Optional sat filters like goes15 goes16")
    parser.add_argument("--show-file-details", action="store_true")
    parser.add_argument("--make-plots", action="store_true")
    args = parser.parse_args()

    files = collect_files(args.root, args.satellites)
    if not files:
        print("No interim GOES MAG parquet files found.")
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
            print_all_null_columns(df)
            print_constant_columns(df)
            print_quality_summary(df)
            print_orbit_summary(df)
            print_vector_presence(df)

        if args.make_plots:
            try:
                make_plots(df, path, args.fig_root)
                print(f"saved plots for {path}")
            except Exception as e:
                print(f"failed plotting for {path}: {e}")


if __name__ == "__main__":
    main()

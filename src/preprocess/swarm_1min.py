#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "timestamp",
    "satellite",
    "latitude_deg_mean",
    "longitude_deg_mean",
    "radius_m_mean",
    "f_nT_mean",
    "b_north_nT_mean",
    "b_east_nT_mean",
    "b_center_nT_mean",
    "n_valid_f_1min",
    "n_valid_b_north_1min",
    "n_valid_b_east_1min",
    "n_valid_b_center_1min",
    "n_valid_1min_points",
    "flags_f_max",
    "flags_b_max",
    "source_collection",
    "n_rows_1min_total",
    "f_missing_frac_1min",
    "b_missing_frac_1min",
]


def is_monthly_file(path: Path) -> bool:
    return path.parent.name.isdigit() and len(path.parent.name) == 4 and path.name.count("_") == 2


def output_path(infile: Path, output_dir: Path) -> Path:
    sat = infile.parent.parent.name
    year = infile.parent.name
    out_dir = output_dir / sat / year
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = infile.name.replace(".parquet", "_1min.parquet")
    return out_dir / out_name


def aggregate_month(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df["timestamp_1min"] = df["timestamp"].dt.floor("min")

    num_cols = [
        "latitude_deg",
        "longitude_deg",
        "radius_m",
        "f_nT",
        "b_north_nT",
        "b_east_nT",
        "b_center_nT",
        "flags_f",
        "flags_b",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    lon_rad = np.deg2rad(df["longitude_deg"])
    df["lon_sin"] = np.sin(lon_rad)
    df["lon_cos"] = np.cos(lon_rad)

    df["b_all_valid"] = df[["b_north_nT", "b_east_nT", "b_center_nT"]].notna().all(axis=1).astype("int16")
    df["f_is_missing"] = df["f_nT"].isna().astype("int16")
    df["b_any_missing"] = df[["b_north_nT", "b_east_nT", "b_center_nT"]].isna().any(axis=1).astype("int16")

    grouped = (
        df.groupby("timestamp_1min", sort=True)
        .agg(
            satellite=("satellite", "first"),
            latitude_deg_mean=("latitude_deg", "mean"),
            lon_sin_mean=("lon_sin", "mean"),
            lon_cos_mean=("lon_cos", "mean"),
            radius_m_mean=("radius_m", "mean"),
            f_nT_mean=("f_nT", "mean"),
            b_north_nT_mean=("b_north_nT", "mean"),
            b_east_nT_mean=("b_east_nT", "mean"),
            b_center_nT_mean=("b_center_nT", "mean"),
            n_valid_f_1min=("f_nT", "count"),
            n_valid_b_north_1min=("b_north_nT", "count"),
            n_valid_b_east_1min=("b_east_nT", "count"),
            n_valid_b_center_1min=("b_center_nT", "count"),
            n_valid_1min_points=("b_all_valid", "sum"),
            flags_f_max=("flags_f", "max"),
            flags_b_max=("flags_b", "max"),
            source_collection=("source_collection", "first"),
            n_rows_1min_total=("timestamp", "size"),
            f_missing_frac_1min=("f_is_missing", "mean"),
            b_missing_frac_1min=("b_any_missing", "mean"),
        )
        .reset_index()
        .rename(columns={"timestamp_1min": "timestamp"})
    )

    grouped["longitude_deg_mean"] = np.rad2deg(
        np.arctan2(grouped["lon_sin_mean"], grouped["lon_cos_mean"])
    )
    grouped = grouped.drop(columns=["lon_sin_mean", "lon_cos_mean"])

    grouped["flags_f_max"] = grouped["flags_f_max"].astype("Int64")
    grouped["flags_b_max"] = grouped["flags_b_max"].astype("Int64")
    grouped["n_valid_f_1min"] = grouped["n_valid_f_1min"].astype("int16")
    grouped["n_valid_b_north_1min"] = grouped["n_valid_b_north_1min"].astype("int16")
    grouped["n_valid_b_east_1min"] = grouped["n_valid_b_east_1min"].astype("int16")
    grouped["n_valid_b_center_1min"] = grouped["n_valid_b_center_1min"].astype("int16")
    grouped["n_valid_1min_points"] = grouped["n_valid_1min_points"].astype("int16")
    grouped["n_rows_1min_total"] = grouped["n_rows_1min_total"].astype("int16")

    grouped = grouped.sort_values("timestamp").reset_index(drop=True)
    return grouped[OUTPUT_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate monthly Swarm interim parquet files to vectorized 1-minute cadence.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/interim/swarm"),
        help="Directory containing monthly cleaned Swarm parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/preprocessed/swarm_1min"),
        help="Directory for 1-minute pre-CHAOS Swarm parquet files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    args = parser.parse_args()

    files = sorted([p for p in args.input_dir.rglob("swarm_*.parquet") if is_monthly_file(p)])
    if not files:
        raise FileNotFoundError(f"No monthly Swarm parquet files found under {args.input_dir}")

    for infile in files:
        try:
            outfile = output_path(infile, args.output_dir)
            if outfile.exists() and not args.force:
                print(f"skip existing {outfile}")
                continue

            df = pd.read_parquet(infile)
            out = aggregate_month(df)
            out.to_parquet(outfile, index=False)
            print(f"wrote {outfile} rows={len(out)}")
        except Exception as e:
            print(f"failed {infile} error={e}")


if __name__ == "__main__":
    main()

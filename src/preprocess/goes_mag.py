#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_ROOT = Path("data/interim/goes_mag")
DEFAULT_OUTPUT_ROOT = Path("data/preprocessed/goes_mag")


CORE_VECTOR_COLS = [
    "b_gsm_x", "b_gsm_y", "b_gsm_z",
    "b_vdh_x", "b_vdh_y", "b_vdh_z",
]

OPTIONAL_COLS = [
    "b_total_nT",
    "num_points",
    "b_quality",
    "quality",
    "method",
    "dqf",
    "orbit_radius_m",
    "orbit_longitude_deg",
    "orbit_latitude_deg",
    "orbit_llr_geo_radius_m",
    "orbit_llr_geo_longitude_deg",
    "orbit_llr_geo_latitude_deg",
]

DROP_COLUMNS_IF_PRESENT = [
    "source_file",
    "source_type",
]


def collect_files(root: Path, satellites: list[str] | None) -> list[Path]:
    files = sorted(root.rglob("*.parquet"))
    if satellites:
        sat_set = set(satellites)
        files = [p for p in files if p.parent.parent.name in sat_set]
    return files


def ensure_sat_id(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    if "sat_id" not in df.columns:
        df["sat_id"] = path.parent.parent.name
    return df


def minute_reindex(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(df["timestamp"])
    full_index = pd.date_range(ts.min().floor("min"), ts.max().floor("min"), freq="1min")

    df = df.set_index("timestamp")
    df = df.reindex(full_index)
    df.index.name = "timestamp"
    df = df.reset_index()

    if "sat_id" in df.columns:
        df["sat_id"] = df["sat_id"].ffill().bfill()

    return df


def pick_orbit_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "orbit_longitude_deg" not in df.columns and "orbit_llr_geo_longitude_deg" in df.columns:
        df["orbit_longitude_deg"] = df["orbit_llr_geo_longitude_deg"]

    if "orbit_latitude_deg" not in df.columns and "orbit_llr_geo_latitude_deg" in df.columns:
        df["orbit_latitude_deg"] = df["orbit_llr_geo_latitude_deg"]

    if "orbit_radius_m" not in df.columns and "orbit_llr_geo_radius_m" in df.columns:
        df["orbit_radius_m"] = df["orbit_llr_geo_radius_m"]

    return df


def build_mag_source(df: pd.DataFrame) -> pd.Series:
    label = "goesr" if "b_quality" in df.columns or "dqf" in df.columns else "legacy"
    return pd.Series(label, index=df.index, dtype="object")


def harmonize_quality(df: pd.DataFrame) -> pd.DataFrame:
    if "quality_summary" not in df.columns:
        if "b_quality" in df.columns:
            df["quality_summary"] = pd.to_numeric(df["b_quality"], errors="coerce")
        elif "quality" in df.columns:
            df["quality_summary"] = pd.to_numeric(df["quality"], errors="coerce")
        else:
            df["quality_summary"] = pd.NA
    return df


def sanitize_orbit(df: pd.DataFrame) -> pd.DataFrame:
    if "orbit_radius_m" in df.columns:
        r = pd.to_numeric(df["orbit_radius_m"], errors="coerce")
        # Conservative GEO sanity band: about 4.0e7 to 4.3e7 m
        df["orbit_radius_m"] = r.where((r >= 4.0e7) & (r <= 4.3e7), np.nan)

    if "orbit_longitude_deg" in df.columns:
        lon = pd.to_numeric(df["orbit_longitude_deg"], errors="coerce")
        df["orbit_longitude_deg"] = lon.where((lon >= -180) & (lon <= 180), np.nan)

    if "orbit_latitude_deg" in df.columns:
        lat = pd.to_numeric(df["orbit_latitude_deg"], errors="coerce")
        df["orbit_latitude_deg"] = lat.where((lat >= -90) & (lat <= 90), np.nan)

    return df


def drop_all_null_columns(df: pd.DataFrame, protected: list[str]) -> pd.DataFrame:
    removable = [c for c in df.columns if c not in protected]
    all_null = [c for c in removable if df[c].isna().all()]
    if all_null:
        df = df.drop(columns=all_null)
    return df


def standardize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    float_cols = [
        "b_total_nT",
        "b_gsm_x", "b_gsm_y", "b_gsm_z",
        "b_vdh_x", "b_vdh_y", "b_vdh_z",
        "orbit_longitude_deg",
        "orbit_latitude_deg",
        "orbit_radius_m",
    ]
    int_cols = [
        "quality_summary",
        "num_points",
        "method",
        "dqf",
    ]
    bool_cols = [
        "mag_valid",
    ]

    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    for col in int_cols:
        if col in df.columns:
            df[col] = pd.array(pd.to_numeric(df[col], errors="coerce"), dtype="Int64")

    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype("boolean")

    return df


def preprocess_file(path: Path, output_root: Path) -> Path:
    df = pd.read_parquet(path)
    df = ensure_sat_id(df, path)

    for col in DROP_COLUMNS_IF_PRESENT:
        if col in df.columns:
            df = df.drop(columns=col)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = minute_reindex(df)
    df = pick_orbit_columns(df)
    df = harmonize_quality(df)
    df["mag_source"] = build_mag_source(df)

    keep_candidates = ["timestamp", "sat_id", "mag_source"] + CORE_VECTOR_COLS + OPTIONAL_COLS + ["quality_summary"]
    keep_cols = [c for c in keep_candidates if c in df.columns]
    df = df[keep_cols]

    for col in CORE_VECTOR_COLS:
        if col not in df.columns:
            df[col] = np.nan

    df = sanitize_orbit(df)

    vec_cols = [c for c in CORE_VECTOR_COLS if c in df.columns]
    if "b_total_nT" in df.columns:
        df["mag_valid"] = df[vec_cols + ["b_total_nT"]].notna().any(axis=1)
    else:
        df["mag_valid"] = df[vec_cols].notna().any(axis=1)

    ordered_cols = [
        "timestamp",
        "sat_id",
        "mag_source",
        "b_total_nT",
        "b_gsm_x", "b_gsm_y", "b_gsm_z",
        "b_vdh_x", "b_vdh_y", "b_vdh_z",
        "quality_summary",
        "num_points",
        "method",
        "dqf",
        "orbit_longitude_deg",
        "orbit_latitude_deg",
        "orbit_radius_m",
        "mag_valid",
    ]
    ordered_cols = [c for c in ordered_cols if c in df.columns]
    df = df[ordered_cols]

    protected = ["timestamp", "sat_id", "mag_source", "mag_valid"]
    df = drop_all_null_columns(df, protected)
    df = standardize_dtypes(df)

    sat_id = str(df["sat_id"].dropna().iloc[0])
    month_start = pd.to_datetime(df["timestamp"].dropna().iloc[0])
    year = f"{month_start.year:04d}"
    yyyymm = f"{month_start.year:04d}{month_start.month:02d}"

    outdir = output_root / sat_id / year
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"{sat_id}_{yyyymm}.parquet"
    df.to_parquet(outpath, index=False)
    return outpath


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess interim GOES MAG parquet files.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--satellites", nargs="*", default=None, help="Optional sat filters like goes15 goes16")
    args = parser.parse_args()

    files = collect_files(args.input_root, args.satellites)
    if not files:
        print("No interim GOES MAG parquet files found.")
        return

    outputs = []
    for path in files:
        try:
            outpath = preprocess_file(path, args.output_root)
            outputs.append(outpath)
            print(f"wrote {outpath}")
        except Exception as e:
            print(f"failed preprocessing {path}: {e}")

    print(f"\nDone. Wrote {len(outputs)} files.")


if __name__ == "__main__":
    main()

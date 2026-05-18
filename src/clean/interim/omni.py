#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd

OMNI_COLUMNS = [
    "year",
    "doy",
    "hour",
    "minute",
    "imf_spacecraft_id",
    "plasma_spacecraft_id",
    "n_points_imf_avg",
    "n_points_plasma_avg",
    "percent_interpolation",
    "timeshift_sec",
    "time_between_obs_sec",
    "bt_nT",
    "bx_gse_gsm_nT",
    "by_gsm_nT",
    "bz_gsm_nT",
    "speed_km_s",
    "vx_gse_km_s",
    "vy_gse_km_s",
    "vz_gse_km_s",
    "proton_density_n_cc",
    "proton_temperature_K",
    "flow_pressure_nPa",
]


def read_omni_lst(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=OMNI_COLUMNS,
        engine="python",
        dtype=str,
    )

    df = df[df["year"].str.fullmatch(r"\d{4}", na=False)].copy()

    int_cols = ["year", "doy", "hour", "minute"]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    float_cols = [c for c in OMNI_COLUMNS if c not in int_cols]
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    base = pd.to_datetime(df["year"].astype(str), format="%Y", errors="coerce")
    df["datetime"] = (
        base
        + pd.to_timedelta(df["doy"] - 1, unit="D")
        + pd.to_timedelta(df["hour"], unit="h")
        + pd.to_timedelta(df["minute"], unit="m")
    )
    df["date"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M")
    df["yyyymm"] = df["datetime"].dt.strftime("%Y%m")

    return df


def write_monthly_parquets(df: pd.DataFrame, output_root: Path) -> None:
    if df.empty:
        return

    year = int(df["year"].dropna().iloc[0])
    year_dir = output_root / f"{year}"
    year_dir.mkdir(parents=True, exist_ok=True)

    for yyyymm, group in df.groupby("yyyymm", sort=True):
        out_path = year_dir / f"omni_{yyyymm}.parquet"
        group = (
            group.drop(columns=["yyyymm"])
            .sort_values("datetime")
            .reset_index(drop=True)
        )
        group.to_parquet(out_path, index=False)


def convert_all(input_dir: Path, output_dir: Path) -> None:
    files = sorted(input_dir.glob("omni_min_*.lst"))
    if not files:
        raise FileNotFoundError(f"No omni_min_*.lst files found in {input_dir}")

    for path in files:
        df = read_omni_lst(path)
        write_monthly_parquets(df, output_dir)
        print(f"Converted {path} -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert yearly OMNI .lst files into monthly parquet files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/raw/omni"),
        help="Directory containing omni_min_YYYY.lst files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/interim/omni"),
        help="Directory to write monthly parquet files",
    )
    args = parser.parse_args()

    convert_all(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()

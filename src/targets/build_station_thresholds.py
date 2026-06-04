#!/usr/bin/env python3
"""
Build frozen station-specific target thresholds from the cleaned fused dataset.

Purpose
-------
Estimate per-station p95 and p99 thresholds from the training split only using the
canonical SuperMAG target source column:

    supermag_abs_dbdt_nt_per_min

These thresholds are then frozen and used later to create the six binary targets:
    - target_geq_p95_30m
    - target_geq_p99_30m
    - target_geq_p95_60m
    - target_geq_p99_60m
    - target_geq_p95_120m
    - target_geq_p99_120m

Reads
-----
data/fused/interim/{YYYY}/station_time_reduced_plus_target_{YYYYMM}.parquet

Writes
------
data/fused/metadata/station_thresholds.csv

Expected split config
---------------------
A CSV with at least:
    year,split

Example:
    year,split
    2015,train
    2016,train
    2017,train
    2018,train
    2019,train
    2020,train
    2021,train
    2022,val
    2023,val
    2024,test
"""

#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

TARGET_SOURCE_COL = "supermag_abs_dbdt_nt_per_min"
STATION_COL = "station"
TIMESTAMP_COL = "timestamp"

DEFAULT_INPUT_DIR = Path("data/fused/interim")
DEFAULT_OUTPUT_CSV = Path("data/fused/metadata/station_thresholds.csv")

DEFAULT_TRAIN_START_YEAR = 2015
DEFAULT_TRAIN_END_YEAR = 2022


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build frozen station-specific p95/p99 thresholds from training-only "
            "cleaned fused station-time parquet files using Polars."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Root of cleaned fused monthly parquet files.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path for station thresholds.",
    )
    parser.add_argument(
        "--train-start-year",
        type=int,
        default=DEFAULT_TRAIN_START_YEAR,
        help="First training year to include.",
    )
    parser.add_argument(
        "--train-end-year",
        type=int,
        default=DEFAULT_TRAIN_END_YEAR,
        help="Last training year to include.",
    )
    parser.add_argument(
        "--months",
        nargs="*",
        default=None,
        help="Optional YYYYMM filters.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output CSV.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def discover_train_files(
    input_root: Path,
    train_start_year: int,
    train_end_year: int,
    months: list[str] | None,
) -> list[Path]:
    files = sorted(input_root.rglob("station_time_reduced_plus_target_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No station_time_reduced_plus_target_*.parquet files found under {input_root}"
        )

    keep_months = set(months) if months else None
    selected: list[Path] = []

    for path in files:
        yyyymm = path.stem.split("_")[-1]
        year = int(yyyymm[:4])

        if keep_months is not None and yyyymm not in keep_months:
            continue
        if train_start_year <= year <= train_end_year:
            selected.append(path)

    if not selected:
        raise FileNotFoundError(
            f"No cleaned fused parquet files matched training years "
            f"{train_start_year}-{train_end_year}."
        )

    return selected


def scan_training_data(files: list[Path]) -> pl.LazyFrame:
    lfs: list[pl.LazyFrame] = []

    for path in files:
        lf = pl.scan_parquet(str(path))
        schema_names = set(lf.collect_schema().names())

        required = {STATION_COL, TIMESTAMP_COL, TARGET_SOURCE_COL}
        missing = required - schema_names
        if missing:
            raise ValueError(
                f"{path.name}: missing required columns: {sorted(missing)}"
            )

        lfs.append(
            lf.select(
                [
                    pl.col(STATION_COL).cast(pl.Utf8, strict=False).alias(STATION_COL),
                    pl.col(TIMESTAMP_COL)
                    .cast(pl.Datetime(time_unit="us", time_zone="UTC"), strict=False)
                    .alias(TIMESTAMP_COL),
                    pl.col(TARGET_SOURCE_COL)
                    .cast(pl.Float64, strict=False)
                    .alias(TARGET_SOURCE_COL),
                ]
            ).filter(
                pl.col(STATION_COL).is_not_null()
                & pl.col(TIMESTAMP_COL).is_not_null()
                & pl.col(TARGET_SOURCE_COL).is_not_null()
            )
        )

    if not lfs:
        raise ValueError("No usable training parquet files found.")

    return pl.concat(lfs, how="vertical_relaxed").sort([STATION_COL, TIMESTAMP_COL])


def compute_station_thresholds(lf: pl.LazyFrame) -> pl.DataFrame:
    thresholds = (
        lf.group_by(STATION_COL)
        .agg(
            [
                pl.len().alias("n_samples"),
                pl.col(TARGET_SOURCE_COL).min().alias("min_value"),
                pl.col(TARGET_SOURCE_COL).median().alias("median_value"),
                pl.col(TARGET_SOURCE_COL).max().alias("max_value"),
                pl.col(TARGET_SOURCE_COL).quantile(0.95).alias("p95"),
                pl.col(TARGET_SOURCE_COL).quantile(0.99).alias("p99"),
            ]
        )
        .sort(STATION_COL)
        .collect(engine="streaming")
    )

    if thresholds.height == 0:
        raise ValueError("No threshold rows were produced.")

    bad_null = thresholds.filter(pl.col("p95").is_null() | pl.col("p99").is_null())
    if bad_null.height > 0:
        bad_stations = bad_null.get_column(STATION_COL).to_list()
        raise ValueError(f"Failed to compute thresholds for stations: {bad_stations}")

    bad_order = thresholds.filter(pl.col("p99") < pl.col("p95"))
    if bad_order.height > 0:
        bad_stations = bad_order.get_column(STATION_COL).to_list()
        raise ValueError(
            f"Found stations with p99 < p95, which should not happen: {bad_stations}"
        )

    return thresholds


def write_thresholds_csv(df: pl.DataFrame, output_csv: Path, force: bool) -> None:
    if output_csv.exists() and not force:
        raise FileExistsError(
            f"Output exists and --force was not provided: {output_csv}"
        )

    ensure_dir(output_csv.parent)
    df.write_csv(output_csv)


def main() -> None:
    args = parse_args()

    if args.train_end_year < args.train_start_year:
        raise ValueError("--train-end-year must be >= --train-start-year")

    train_files = discover_train_files(
        input_root=args.input_dir,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        months=args.months,
    )

    train_lf = scan_training_data(train_files)
    thresholds_df = compute_station_thresholds(train_lf)
    write_thresholds_csv(thresholds_df, args.output_csv, args.force)

    row_count = (
        train_lf.select(pl.len().alias("rows"))
        .collect(engine="streaming")
        .item()
    )

    print(f"Training years used: {args.train_start_year}-{args.train_end_year}")
    print(f"Training files used: {len(train_files)}")
    print(f"Stations written: {thresholds_df.select(pl.col(STATION_COL).n_unique()).item()}")
    print(f"Rows used: {int(row_count)}")
    print(f"Output written to: {args.output_csv}")


if __name__ == "__main__":
    main()



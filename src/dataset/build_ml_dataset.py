#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl


DEFAULT_INPUT_ROOT = Path("data/features/engineered")
DEFAULT_OUTPUT_ROOT = Path("data/ml")
DEFAULT_SPLIT_SUMMARY = Path("data/figures/features/candidate_split_summary.csv")

CLASSIFICATION_TARGET = "y_event_t_plus_60"
REGRESSION_TARGET = "y_gic_proxy_t_plus_60"
FORECAST_HORIZON_MIN = 60

METADATA_COLS = ["timestamp", "target_time", "station", "year", "month", "yyyymm"]
NON_FEATURE_COLS = set(METADATA_COLS + [CLASSIFICATION_TARGET, REGRESSION_TARGET, "forecast_horizon_min"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ML-ready train/val/test datasets from engineered feature parquet files using Polars."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--months", nargs="*", default=None, help="Optional YYYYMM filters for feature files.")
    parser.add_argument(
        "--split-summary-csv",
        type=Path,
        default=DEFAULT_SPLIT_SUMMARY,
        help="Optional split summary from features inspection.",
    )
    parser.add_argument(
        "--split-by",
        choices=["year", "date"],
        default="year",
        help="Split strategy: year-based (default) or explicit date ranges from --split-config-json.",
    )
    parser.add_argument(
        "--split-config-json",
        type=Path,
        default=None,
        help="Optional JSON containing date ranges for train/val/test when --split-by date.",
    )
    parser.add_argument(
        "--drop-missing-targets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows missing task target before writing each task split.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def discover_feature_files(root: Path, months: list[str] | None) -> list[Path]:
    files = sorted(root.rglob("features_*.parquet"))
    if months:
        keep = set(months)
        files = [p for p in files if p.stem.split("_")[-1] in keep]
    return files


def scan_features(files: list[Path]) -> pl.LazyFrame:
    if not files:
        raise FileNotFoundError("No engineered feature files found.")

    lfs: list[pl.LazyFrame] = []
    for path in files:
        lf = pl.scan_parquet(str(path))
        schema = set(lf.collect_schema().names())

        if "timestamp" not in schema or "station" not in schema:
            raise ValueError(f"Missing required columns in {path}")

        exprs = [
            pl.col("timestamp").cast(pl.Datetime(time_unit="us", time_zone="UTC"), strict=False).alias("timestamp"),
            pl.col("station").cast(pl.Utf8, strict=False).str.to_uppercase().alias("station"),
        ]

        if "target_time" in schema:
            exprs.append(
                pl.col("target_time").cast(pl.Datetime(time_unit="us", time_zone="UTC"), strict=False).alias("target_time")
            )

        lfs.append(
            lf.with_columns(exprs).filter(
                pl.col("timestamp").is_not_null() & pl.col("station").is_not_null()
            )
        )

    lf = pl.concat(lfs, how="diagonal_relaxed")

    schema = set(lf.collect_schema().names())
    extra_exprs = []
    if "year" not in schema:
        extra_exprs.append(pl.col("timestamp").dt.year().cast(pl.Int16).alias("year"))
    if "month" not in schema:
        extra_exprs.append(pl.col("timestamp").dt.strftime("%Y-%m").alias("month"))
    if "yyyymm" not in schema:
        extra_exprs.append(pl.col("timestamp").dt.strftime("%Y%m").alias("yyyymm"))

    if extra_exprs:
        lf = lf.with_columns(extra_exprs)

    return lf.sort(["station", "timestamp"])


def derive_year_split_map(lf: pl.LazyFrame, split_summary_csv: Path) -> tuple[dict[int, str], dict]:
    years = (
        lf.select(pl.col("year").drop_nulls().unique().sort())
        .collect(engine="streaming")
        .get_column("year")
        .to_list()
    )
    years = [int(y) for y in years]

    split_map: dict[int, str] = {}

    if split_summary_csv.exists():
        split_df = pl.read_csv(split_summary_csv)
        if {"year", "suggested_split"}.issubset(set(split_df.columns)):
            valid_rows = split_df.filter(pl.col("suggested_split").is_in(["train", "val", "test"]))
            for row in valid_rows.iter_rows(named=True):
                split_map[int(row["year"])] = str(row["suggested_split"])

    if not split_map:
        if len(years) >= 3:
            split_map = {y: "train" for y in years[:-2]}
            split_map[years[-2]] = "val"
            split_map[years[-1]] = "test"
        elif len(years) == 2:
            split_map = {years[0]: "train", years[1]: "test"}
        elif len(years) == 1:
            split_map = {years[0]: "train"}

    config = {"strategy": "year", "year_assignments": split_map}
    return split_map, config


def parse_date_split_config(config_path: Path) -> dict:
    if config_path is None or not config_path.exists():
        raise FileNotFoundError("--split-config-json is required for --split-by date")

    data = json.loads(config_path.read_text())
    for split in ["train", "val", "test"]:
        if split not in data:
            raise ValueError(f"Missing '{split}' in split config.")
        if "start" not in data[split] or "end" not in data[split]:
            raise ValueError(f"Missing start/end for split '{split}'.")
    return data


def assign_splits(lf: pl.LazyFrame, args: argparse.Namespace) -> tuple[pl.LazyFrame, dict]:
    if args.split_by == "year":
        split_map, config = derive_year_split_map(lf, args.split_summary_csv)
        split_expr = (
            pl.col("year")
            .replace(split_map, default=None)
            .cast(pl.Utf8)
            .alias("split")
        )
        return lf.with_columns(split_expr), config

    config = parse_date_split_config(args.split_config_json)
    train_start = pl.lit(config["train"]["start"]).str.strptime(pl.Datetime, strict=False).dt.replace_time_zone("UTC")
    train_end = pl.lit(config["train"]["end"]).str.strptime(pl.Datetime, strict=False).dt.replace_time_zone("UTC")
    val_start = pl.lit(config["val"]["start"]).str.strptime(pl.Datetime, strict=False).dt.replace_time_zone("UTC")
    val_end = pl.lit(config["val"]["end"]).str.strptime(pl.Datetime, strict=False).dt.replace_time_zone("UTC")
    test_start = pl.lit(config["test"]["start"]).str.strptime(pl.Datetime, strict=False).dt.replace_time_zone("UTC")
    test_end = pl.lit(config["test"]["end"]).str.strptime(pl.Datetime, strict=False).dt.replace_time_zone("UTC")

    split_expr = (
        pl.when((pl.col("timestamp") >= train_start) & (pl.col("timestamp") <= train_end)).then(pl.lit("train"))
        .when((pl.col("timestamp") >= val_start) & (pl.col("timestamp") <= val_end)).then(pl.lit("val"))
        .when((pl.col("timestamp") >= test_start) & (pl.col("timestamp") <= test_end)).then(pl.lit("test"))
        .otherwise(None)
        .alias("split")
    )
    return lf.with_columns(split_expr), {"strategy": "date", "ranges": config}


def choose_feature_columns(lf: pl.LazyFrame) -> tuple[list[str], list[str]]:
    schema = lf.collect_schema()
    feature_cols: list[str] = []
    dropped_cols: list[str] = []

    numeric_like = {
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        pl.Float32, pl.Float64, pl.Boolean,
    }

    for c, dtype in schema.items():
        low = c.lower()

        if c in NON_FEATURE_COLS or c == "split":
            dropped_cols.append(c)
            continue

        if any(tok in low for tok in ["target", "future", "lead", "t_plus"]):
            dropped_cols.append(c)
            continue

        if dtype in numeric_like:
            feature_cols.append(c)
        else:
            dropped_cols.append(c)

    return sorted(feature_cols), sorted(set(dropped_cols))


def validate_split_boundaries(lf: pl.LazyFrame) -> pl.DataFrame:
    ranges = (
        lf.filter(pl.col("split").is_in(["train", "val", "test"]))
        .group_by("split")
        .agg(
            pl.len().alias("rows"),
            pl.col("timestamp").min().alias("min_time"),
            pl.col("timestamp").max().alias("max_time"),
        )
        .collect(engine="streaming")
    )

    split_map = {row["split"]: row for row in ranges.iter_rows(named=True)}
    reports: list[dict] = []

    for split in ["train", "val", "test"]:
        row = split_map.get(split)
        if row is None:
            reports.append({"check": f"split_nonempty_{split}", "status": "warn", "details": "split has zero rows"})
        else:
            reports.append(
                {
                    "check": f"split_nonempty_{split}",
                    "status": "pass",
                    "details": f"rows={row['rows']}, min={row['min_time']}, max={row['max_time']}",
                }
            )

    def add_pair_check(left: str, right: str, label: str) -> None:
        lrow = split_map.get(left)
        rrow = split_map.get(right)
        if lrow is None or rrow is None:
            return
        status = "pass" if lrow["max_time"] < rrow["min_time"] else "fail"
        reports.append(
            {
                "check": label,
                "status": status,
                "details": f"{left}_max={lrow['max_time']}, {right}_min={rrow['min_time']}",
            }
        )

    add_pair_check("train", "val", "train_before_val")
    add_pair_check("val", "test", "val_before_test")
    if "val" not in split_map:
        add_pair_check("train", "test", "train_before_test")

    return pl.DataFrame(reports)


def build_task_lazyframe(
    lf: pl.LazyFrame,
    *,
    target_col: str,
    feature_cols: list[str],
    metadata_cols: list[str],
    drop_missing_target: bool,
) -> pl.LazyFrame:
    keep_cols = [c for c in metadata_cols + feature_cols + [target_col, "split"] if c in lf.collect_schema().names()]
    out = lf.select(keep_cols)

    if drop_missing_target:
        out = out.filter(pl.col(target_col).is_not_null())

    return out.sort(["station", "timestamp"])


def write_split_files(task_lf: pl.LazyFrame, task_dir: Path, force: bool) -> dict[str, int]:
    ensure_dir(task_dir)
    counts_df = (
        task_lf.group_by("split")
        .agg(pl.len().alias("rows"))
        .collect(engine="streaming")
    )
    count_map = {row["split"]: int(row["rows"]) for row in counts_df.iter_rows(named=True)}
    counts = {split: count_map.get(split, 0) for split in ["train", "val", "test"]}

    for split in ["train", "val", "test"]:
        out_path = task_dir / f"{split}.parquet"
        if out_path.exists() and not force:
            print(f"skip (exists): {out_path}")
            continue

        (
            task_lf
            .filter(pl.col("split") == split)
            .sink_parquet(str(out_path))
        )
        print(f"wrote {out_path} rows={counts[split]}")

    return counts


def summarize_task(task_lf: pl.LazyFrame, target_col: str, task_name: str) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []

    for split in ["train", "val", "test"]:
        split_lf = task_lf.filter(pl.col("split") == split)

        count = split_lf.select(pl.len().alias("rows")).collect(engine="streaming").item()
        if int(count) == 0:
            frames.append(
                pl.DataFrame(
                    {
                        "task": [task_name],
                        "split": [split],
                        "rows": [0],
                        "stations": [0],
                        "min_time": [None],
                        "max_time": [None],
                        "event_rate": [None],
                        "target_mean": [None],
                        "target_p95": [None],
                    }
                )
            )
            continue

        if target_col == CLASSIFICATION_TARGET:
            summary = (
                split_lf.select(
                    pl.lit(task_name).alias("task"),
                    pl.lit(split).alias("split"),
                    pl.len().alias("rows"),
                    pl.col("station").n_unique().alias("stations"),
                    pl.col("timestamp").min().alias("min_time"),
                    pl.col("timestamp").max().alias("max_time"),
                    pl.col(target_col).cast(pl.Float64, strict=False).mean().alias("event_rate"),
                    pl.col(target_col).cast(pl.Float64, strict=False).mean().alias("target_mean"),
                    pl.col(target_col).cast(pl.Float64, strict=False).quantile(0.95).alias("target_p95"),
                )
                .collect(engine="streaming")
            )
        else:
            summary = (
                split_lf.select(
                    pl.lit(task_name).alias("task"),
                    pl.lit(split).alias("split"),
                    pl.len().alias("rows"),
                    pl.col("station").n_unique().alias("stations"),
                    pl.col("timestamp").min().alias("min_time"),
                    pl.col("timestamp").max().alias("max_time"),
                    pl.lit(None).cast(pl.Float64).alias("event_rate"),
                    pl.col(target_col).cast(pl.Float64, strict=False).mean().alias("target_mean"),
                    pl.col(target_col).cast(pl.Float64, strict=False).quantile(0.95).alias("target_p95"),
                )
                .collect(engine="streaming")
            )

        frames.append(summary)

    return pl.concat(frames, how="vertical")


def write_metadata(
    output_root: Path,
    *,
    feature_cols: list[str],
    dropped_non_feature_cols: list[str],
    split_config: dict,
    summary_df: pl.DataFrame,
    split_validation_df: pl.DataFrame,
) -> None:
    meta_dir = output_root / "metadata"
    ensure_dir(meta_dir)

    (meta_dir / "feature_columns.json").write_text(
        json.dumps({"feature_columns": feature_cols}, indent=2, sort_keys=True)
    )
    (meta_dir / "dropped_non_feature_columns.json").write_text(
        json.dumps({"dropped_non_feature_columns": dropped_non_feature_cols}, indent=2, sort_keys=True)
    )
    (meta_dir / "target_columns.json").write_text(
        json.dumps(
            {
                "classification_target": CLASSIFICATION_TARGET,
                "regression_target": REGRESSION_TARGET,
                "forecast_horizon_min": FORECAST_HORIZON_MIN,
            },
            indent=2,
            sort_keys=True,
        )
    )
    (meta_dir / "split_config.json").write_text(json.dumps(split_config, indent=2, sort_keys=True))
    summary_df.write_csv(meta_dir / "dataset_summary.csv")
    split_validation_df.write_csv(meta_dir / "split_validation_report.csv")


def main() -> None:
    args = parse_args()

    files = discover_feature_files(args.input_root, args.months)
    lf = scan_features(files)
    lf, split_config = assign_splits(lf, args)
    lf = lf.filter(pl.col("split").is_in(["train", "val", "test"]))

    assigned_rows = lf.select(pl.len().alias("rows")).collect(engine="streaming").item()
    if int(assigned_rows) == 0:
        raise ValueError("No rows assigned to train/val/test splits. Check split configuration and data coverage.")

    feature_cols, dropped_cols = choose_feature_columns(lf)
    schema_names = set(lf.collect_schema().names())
    metadata_cols = [c for c in METADATA_COLS if c in schema_names]

    split_validation = validate_split_boundaries(lf)
    if "status" in split_validation.columns and split_validation.filter(pl.col("status") == "fail").height > 0:
        write_metadata(
            args.output_root,
            feature_cols=feature_cols,
            dropped_non_feature_cols=dropped_cols,
            split_config=split_config,
            summary_df=pl.DataFrame(),
            split_validation_df=split_validation,
        )
        raise ValueError("Split boundary validation failed. See split_validation_report.csv for details.")

    cls_lf = build_task_lazyframe(
        lf,
        target_col=CLASSIFICATION_TARGET,
        feature_cols=feature_cols,
        metadata_cols=metadata_cols,
        drop_missing_target=args.drop_missing_targets,
    )
    reg_lf = build_task_lazyframe(
        lf,
        target_col=REGRESSION_TARGET,
        feature_cols=feature_cols,
        metadata_cols=metadata_cols,
        drop_missing_target=args.drop_missing_targets,
    )

    cls_counts = write_split_files(cls_lf, args.output_root / "classification", args.force)
    reg_counts = write_split_files(reg_lf, args.output_root / "regression", args.force)

    summary = pl.concat(
        [
            summarize_task(cls_lf, CLASSIFICATION_TARGET, "classification"),
            summarize_task(reg_lf, REGRESSION_TARGET, "regression"),
        ],
        how="vertical",
    )

    write_metadata(
        args.output_root,
        feature_cols=feature_cols,
        dropped_non_feature_cols=dropped_cols,
        split_config=split_config,
        summary_df=summary,
        split_validation_df=split_validation,
    )

    print("\nDone.")
    print(f"Rows by split (classification): {cls_counts}")
    print(f"Rows by split (regression): {reg_counts}")
    print(f"Feature columns kept: {len(feature_cols)}")
    print(f"Metadata written to: {args.output_root / 'metadata'}")


if __name__ == "__main__":
    main()


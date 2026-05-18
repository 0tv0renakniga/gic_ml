#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_INPUT_ROOT = Path("data/features/engineered")
DEFAULT_OUTPUT_ROOT = Path("data/ml")
DEFAULT_SPLIT_SUMMARY = Path("data/figures/features/candidate_split_summary.csv")

CLASSIFICATION_TARGET = "y_event_t_plus_60"
REGRESSION_TARGET = "y_gic_proxy_t_plus_60"

METADATA_COLS = ["timestamp", "target_time", "station", "year", "month", "yyyymm"]
NON_FEATURE_COLS = set(METADATA_COLS + [CLASSIFICATION_TARGET, REGRESSION_TARGET, "forecast_horizon_min"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ML-ready train/val/test datasets from engineered feature parquet files."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--months",
        nargs="*",
        default=None,
        help="Optional YYYYMM filters for feature files.",
    )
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


def discover_feature_files(root: Path, months: list[str] | None) -> list[Path]:
    files = sorted(root.rglob("features_*.parquet"))
    if months:
        keep = set(months)
        files = [p for p in files if p.stem.split("_")[-1] in keep]
    return files


def load_features(files: list[Path]) -> pd.DataFrame:
    if not files:
        raise FileNotFoundError("No engineered feature files found.")
    df = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if "target_time" in df.columns:
        df["target_time"] = pd.to_datetime(df["target_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "station"]).copy()
    df["station"] = df["station"].astype(str).str.upper()
    if "year" not in df.columns:
        df["year"] = df["timestamp"].dt.year.astype("Int16")
    if "month" not in df.columns:
        df["month"] = df["timestamp"].dt.month.astype("Int8")
    if "yyyymm" not in df.columns:
        df["yyyymm"] = df["timestamp"].dt.strftime("%Y%m")
    return df.sort_values(["station", "timestamp"]).reset_index(drop=True)


def derive_year_split_map(df: pd.DataFrame, split_summary_csv: Path) -> tuple[dict[int, str], dict]:
    years = sorted(df["year"].dropna().astype(int).unique().tolist())
    split_map: dict[int, str] = {}

    if split_summary_csv.exists():
        split_df = pd.read_csv(split_summary_csv)
        if {"year", "suggested_split"}.issubset(split_df.columns):
            valid_rows = split_df[split_df["suggested_split"].isin(["train", "val", "test"])]
            if not valid_rows.empty:
                for _, row in valid_rows.iterrows():
                    split_map[int(row["year"])] = str(row["suggested_split"])

    if not split_map:
        # Conservative fallback when candidate summary has no train/val/test assignment.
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


def assign_splits(df: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    out["split"] = pd.NA

    if args.split_by == "year":
        split_map, config = derive_year_split_map(out, args.split_summary_csv)
        out["split"] = out["year"].astype("Int64").map(split_map)
        return out, config

    config = parse_date_split_config(args.split_config_json)
    for split in ["train", "val", "test"]:
        start = pd.Timestamp(config[split]["start"], tz="UTC")
        end = pd.Timestamp(config[split]["end"], tz="UTC")
        mask = (out["timestamp"] >= start) & (out["timestamp"] <= end)
        out.loc[mask, "split"] = split
    return out, {"strategy": "date", "ranges": config}


def choose_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS and c != "split"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_task_dataset(
    df: pd.DataFrame,
    *,
    target_col: str,
    feature_cols: list[str],
    metadata_cols: list[str],
    drop_missing_target: bool,
) -> pd.DataFrame:
    keep_cols = metadata_cols + feature_cols + [target_col, "split"]
    out = df[[c for c in keep_cols if c in df.columns]].copy()
    if drop_missing_target:
        out = out[out[target_col].notna()].copy()
    return out.sort_values(["station", "timestamp"]).reset_index(drop=True)


def write_split_files(task_df: pd.DataFrame, task_dir: Path, force: bool) -> dict[str, int]:
    ensure_dir(task_dir)
    counts: dict[str, int] = {}
    for split in ["train", "val", "test"]:
        out_path = task_dir / f"{split}.parquet"
        split_df = task_df[task_df["split"] == split].copy()
        counts[split] = int(len(split_df))
        if out_path.exists() and not force:
            print(f"skip (exists): {out_path}")
            continue
        split_df.to_parquet(out_path, index=False)
        print(f"wrote {out_path} rows={len(split_df)}")
    return counts


def summarize_task(task_df: pd.DataFrame, target_col: str, task_name: str) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        g = task_df[task_df["split"] == split]
        if g.empty:
            rows.append(
                {
                    "task": task_name,
                    "split": split,
                    "rows": 0,
                    "stations": 0,
                    "min_time": pd.NaT,
                    "max_time": pd.NaT,
                    "event_rate": pd.NA,
                    "target_mean": pd.NA,
                    "target_p95": pd.NA,
                }
            )
            continue

        if target_col == CLASSIFICATION_TARGET:
            target_numeric = g[target_col].astype("boolean").astype("Int8").astype("float32")
            event_rate = float(target_numeric.mean())
        else:
            target_numeric = pd.to_numeric(g[target_col], errors="coerce")
            event_rate = pd.NA
        rows.append(
            {
                "task": task_name,
                "split": split,
                "rows": int(len(g)),
                "stations": int(g["station"].nunique()),
                "min_time": g["timestamp"].min(),
                "max_time": g["timestamp"].max(),
                "event_rate": event_rate,
                "target_mean": target_numeric.mean(),
                "target_p95": target_numeric.quantile(0.95),
            }
        )
    return pd.DataFrame(rows)


def write_metadata(
    output_root: Path,
    *,
    feature_cols: list[str],
    split_config: dict,
    summary_df: pd.DataFrame,
) -> None:
    meta_dir = output_root / "metadata"
    ensure_dir(meta_dir)

    (meta_dir / "feature_columns.json").write_text(
        json.dumps({"feature_columns": feature_cols}, indent=2, sort_keys=True)
    )
    (meta_dir / "target_columns.json").write_text(
        json.dumps(
            {
                "classification_target": CLASSIFICATION_TARGET,
                "regression_target": REGRESSION_TARGET,
            },
            indent=2,
            sort_keys=True,
        )
    )
    (meta_dir / "split_config.json").write_text(json.dumps(split_config, indent=2, sort_keys=True))
    summary_df.to_csv(meta_dir / "dataset_summary.csv", index=False)


def main() -> None:
    args = parse_args()
    files = discover_feature_files(args.input_root, args.months)
    df = load_features(files)
    df, split_config = assign_splits(df, args)
    df = df[df["split"].isin(["train", "val", "test"])].copy()

    if df.empty:
        raise ValueError("No rows assigned to train/val/test splits. Check split configuration and data coverage.")

    feature_cols = choose_feature_columns(df)
    metadata_cols = [c for c in METADATA_COLS if c in df.columns]

    cls_df = build_task_dataset(
        df,
        target_col=CLASSIFICATION_TARGET,
        feature_cols=feature_cols,
        metadata_cols=metadata_cols,
        drop_missing_target=args.drop_missing_targets,
    )
    reg_df = build_task_dataset(
        df,
        target_col=REGRESSION_TARGET,
        feature_cols=feature_cols,
        metadata_cols=metadata_cols,
        drop_missing_target=args.drop_missing_targets,
    )

    cls_counts = write_split_files(cls_df, args.output_root / "classification", args.force)
    reg_counts = write_split_files(reg_df, args.output_root / "regression", args.force)

    summary = pd.concat(
        [
            summarize_task(cls_df, CLASSIFICATION_TARGET, "classification"),
            summarize_task(reg_df, REGRESSION_TARGET, "regression"),
        ],
        ignore_index=True,
    )
    write_metadata(args.output_root, feature_cols=feature_cols, split_config=split_config, summary_df=summary)

    print("\nDone.")
    print(f"Rows by split (classification): {cls_counts}")
    print(f"Rows by split (regression): {reg_counts}")
    print(f"Metadata written to: {args.output_root / 'metadata'}")


if __name__ == "__main__":
    main()

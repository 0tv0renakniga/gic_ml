#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Avoid shadowing stdlib inspect from neighboring file src/eda/fused/inspect.py.
THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR in sys.path:
    sys.path.remove(THIS_DIR)

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a single schema/report artifact for fused, features, and ML-ready datasets."
    )
    parser.add_argument("--fused-root", type=Path, default=Path("data/fused/station_time_master"))
    parser.add_argument("--features-root", type=Path, default=Path("data/features/engineered"))
    parser.add_argument("--ml-root", type=Path, default=Path("data/ml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/figures/schema"))
    return parser.parse_args()


def summarize_dataset(name: str, files: list[Path]) -> tuple[dict, pd.DataFrame]:
    if not files:
        summary = {
            "dataset": name,
            "n_files": 0,
            "n_rows_total": 0,
            "n_columns_union": 0,
            "time_start": pd.NaT,
            "time_end": pd.NaT,
            "stations_nunique": pd.NA,
            "sample_file": "",
        }
        columns = pd.DataFrame(columns=["dataset", "column"])
        return summary, columns

    union_cols: set[str] = set()
    total_rows = 0
    tmin = None
    tmax = None
    station_set: set[str] = set()

    for path in files:
        df = pd.read_parquet(path)
        total_rows += len(df)
        union_cols.update(df.columns.tolist())

        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dropna()
            if not ts.empty:
                cur_min = ts.min()
                cur_max = ts.max()
                tmin = cur_min if tmin is None else min(tmin, cur_min)
                tmax = cur_max if tmax is None else max(tmax, cur_max)

        if "station" in df.columns:
            station_set.update(df["station"].dropna().astype(str).str.upper().unique().tolist())

    summary = {
        "dataset": name,
        "n_files": len(files),
        "n_rows_total": int(total_rows),
        "n_columns_union": int(len(union_cols)),
        "time_start": tmin,
        "time_end": tmax,
        "stations_nunique": int(len(station_set)) if station_set else pd.NA,
        "sample_file": str(files[0]),
    }
    columns = pd.DataFrame({"dataset": name, "column": sorted(union_cols)})
    return summary, columns


def find_files(root: Path, pattern: str) -> list[Path]:
    return sorted(root.rglob(pattern)) if root.exists() else []


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    headers = df.columns.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[h]) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_markdown(
    out_md: Path,
    summary_df: pd.DataFrame,
    split_df: pd.DataFrame,
    columns_df: pd.DataFrame,
) -> None:
    parts = []
    parts.append("# Unified Dataset Schema Report")
    parts.append("")
    parts.append("This artifact summarizes regenerated pipeline outputs for Milestone 3 reporting.")
    parts.append("")
    parts.append("## Dataset Summary")
    parts.append("")
    parts.append(markdown_table(summary_df))
    parts.append("")
    parts.append("## ML Split Summary")
    parts.append("")
    parts.append(markdown_table(split_df))
    parts.append("")
    parts.append("## Column Inventory By Dataset")
    parts.append("")
    for dataset, g in columns_df.groupby("dataset"):
        parts.append(f"### {dataset}")
        parts.append("")
        parts.append(markdown_table(g.reset_index(drop=True)))
        parts.append("")
    out_md.write_text("\n".join(parts))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = {
        "fused_station_time_master": find_files(args.fused_root, "station_time_master_*.parquet"),
        "features_engineered": find_files(args.features_root, "features_*.parquet"),
        "ml_classification": find_files(args.ml_root / "classification", "*.parquet"),
        "ml_regression": find_files(args.ml_root / "regression", "*.parquet"),
    }

    summary_rows = []
    col_parts = []
    for name, files in dataset_specs.items():
        summary, cols = summarize_dataset(name, files)
        summary_rows.append(summary)
        col_parts.append(cols)

    summary_df = pd.DataFrame(summary_rows)
    columns_df = pd.concat(col_parts, ignore_index=True) if col_parts else pd.DataFrame(columns=["dataset", "column"])

    split_path = args.ml_root / "metadata" / "dataset_summary.csv"
    split_df = pd.read_csv(split_path) if split_path.exists() else pd.DataFrame(columns=["task", "split", "rows"])

    summary_df.to_csv(args.output_dir / "schema_dataset_summary.csv", index=False)
    columns_df.to_csv(args.output_dir / "schema_column_inventory.csv", index=False)
    split_df.to_csv(args.output_dir / "schema_ml_split_summary.csv", index=False)

    write_markdown(
        args.output_dir / "schema_report.md",
        summary_df=summary_df,
        split_df=split_df,
        columns_df=columns_df,
    )

    json_payload = {
        "dataset_summary": summary_df.to_dict(orient="records"),
        "ml_split_summary": split_df.to_dict(orient="records"),
    }
    (args.output_dir / "schema_report.json").write_text(json.dumps(json_payload, indent=2, default=str))

    print(f"wrote {args.output_dir / 'schema_report.md'}")
    print(f"wrote {args.output_dir / 'schema_dataset_summary.csv'}")
    print(f"wrote {args.output_dir / 'schema_column_inventory.csv'}")


if __name__ == "__main__":
    main()

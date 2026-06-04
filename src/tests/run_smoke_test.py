#!/usr/bin/env python3
"""Run end-to-end smoke test stages 2-11 on isolated data/test assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Iterable

import pandas as pd

CANONICAL_TARGETS = [
    "target_geq_p95_30m",
    "target_geq_p99_30m",
    "target_geq_p95_60m",
    "target_geq_p99_60m",
    "target_geq_p95_120m",
    "target_geq_p99_120m",
]

SUPPORTED_MODELS = {"climatology", "logistic_regression"}
GOES_SATELLITES = ["goes15", "goes16", "goes17", "goes18"]
SUPERMAG_STATIONS = ["ABK", "MEA", "SOD", "YKC"]
SWARM_SATS = ["A", "B", "C"]
START_LEVELS = ["raw", "fusion", "cleanfused", "targets", "features"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate smoke-test pipeline stages 2-11 using isolated data/test paths."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/test"),
        help="Isolated smoke-test data root.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        required=True,
        help="Inclusive start date YYYY-MM-DD.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        required=True,
        help="Inclusive end date YYYY-MM-DD.",
    )
    parser.add_argument(
        "--months",
        nargs="*",
        default=None,
        help="Optional explicit YYYYMM month tokens; defaults to inferred months from date range.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["climatology", "logistic_regression"],
        help="Smoke-test models to run (default: climatology logistic_regression).",
    )
    parser.add_argument(
        "--targets",
        nargs="*",
        default=CANONICAL_TARGETS,
        help="Target subset for modeling/evaluation.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=["train", "val", "test"],
        help="Evaluation split subset.",
    )
    parser.add_argument(
        "--start-level",
        choices=START_LEVELS,
        default="raw",
        help="Stage to start from: raw, fusion, cleanfused, targets, or features.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite stage outputs when supported.",
    )
    return parser.parse_args()


def stage(name: str) -> None:
    print(f"[stage] {name}")


def run_command(cmd: list[str]) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def assert_exists(path: Path, detail: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{detail}: missing {path}")


def assert_any(paths: Iterable[Path], detail: str) -> None:
    if not any(path.exists() for path in paths):
        rendered = "\n".join(str(p) for p in paths)
        raise FileNotFoundError(f"{detail}: no expected artifacts found among:\n{rendered}")


def assert_nonempty_dir(path: Path, detail: str) -> None:
    if not path.exists() or not any(path.iterdir()):
        raise FileNotFoundError(f"{detail}: missing or empty directory {path}")


def parse_date(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def infer_month_tokens(start_date: pd.Timestamp, end_date: pd.Timestamp) -> list[str]:
    months: list[str] = []
    cursor = pd.Timestamp(year=start_date.year, month=start_date.month, day=1)
    end_month = pd.Timestamp(year=end_date.year, month=end_date.month, day=1)
    while cursor <= end_month:
        months.append(cursor.strftime("%Y%m"))
        cursor = cursor + pd.offsets.MonthBegin(1)
    return months


def validate_month_tokens(months: list[str]) -> None:
    if len(months) != 4:
        raise ValueError(f"Smoke test requires exactly 4 contiguous months, received: {months}")
    parsed = [pd.Timestamp(f"{m[:4]}-{m[4:6]}-01") for m in months]
    for i in range(1, len(parsed)):
        expected = parsed[i - 1] + pd.offsets.MonthBegin(1)
        if parsed[i] != expected:
            raise ValueError(f"Smoke test months must be contiguous, received: {months}")


def write_split_config(data_root: Path, months: list[str]) -> Path:
    validate_month_tokens(months)

    def month_bounds(token: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        start = pd.Timestamp(f"{token[:4]}-{token[4:6]}-01")
        end = (start + pd.offsets.MonthBegin(1)) - pd.Timedelta(days=1)
        return start, end

    train_start, _ = month_bounds(months[0])
    _, train_end = month_bounds(months[1])
    val_start, val_end = month_bounds(months[2])
    test_start, test_end = month_bounds(months[3])

    payload = {
        "train": {
            "start": train_start.strftime("%Y-%m-%d"),
            "end": train_end.strftime("%Y-%m-%d"),
            "start_date": train_start.strftime("%Y-%m-%d"),
            "end_date": train_end.strftime("%Y-%m-%d"),
        },
        "val": {
            "start": val_start.strftime("%Y-%m-%d"),
            "end": val_end.strftime("%Y-%m-%d"),
            "start_date": val_start.strftime("%Y-%m-%d"),
            "end_date": val_end.strftime("%Y-%m-%d"),
        },
        "test": {
            "start": test_start.strftime("%Y-%m-%d"),
            "end": test_end.strftime("%Y-%m-%d"),
            "start_date": test_start.strftime("%Y-%m-%d"),
            "end_date": test_end.strftime("%Y-%m-%d"),
        },
    }

    out_path = data_root / "dataset" / "smoke_test_split_config.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def available_goes_raw_satellites(raw_root: Path, product: str) -> list[str]:
    product_root = raw_root / product
    sats = [sat for sat in GOES_SATELLITES if (product_root / sat).exists()]
    if not sats:
        raise FileNotFoundError(f"No raw {product} satellite directories found under {product_root}")
    return sats


def available_goes_monthly_artifacts(root: Path, first_month: str) -> list[Path]:
    year = first_month[:4]
    return [root / sat / year / f"{sat}_{first_month}.parquet" for sat in GOES_SATELLITES]


def validate_raw_inputs(raw_root: Path) -> tuple[list[str], list[str]]:
    assert_nonempty_dir(raw_root / "omni", "raw omni")
    for sat in SWARM_SATS:
        assert_nonempty_dir(raw_root / "swarm" / sat, f"raw swarm {sat}")
    for station in SUPERMAG_STATIONS:
        assert_nonempty_dir(raw_root / "supermag" / station, f"raw supermag {station}")

    raw_goes_mag_sats = available_goes_raw_satellites(raw_root, "goes_mag")
    raw_goes_xrs_sats = available_goes_raw_satellites(raw_root, "goes_xrs")

    for sat in raw_goes_mag_sats:
        assert_nonempty_dir(raw_root / "goes_mag" / sat, f"raw goes_mag {sat}")
    for sat in raw_goes_xrs_sats:
        assert_nonempty_dir(raw_root / "goes_xrs" / sat, f"raw goes_xrs {sat}")

    return raw_goes_mag_sats, raw_goes_xrs_sats


def validate_fusion_inputs(preprocess_root: Path, first_month: str) -> None:
    year = first_month[:4]
    assert_exists(preprocess_root / "omni" / year / f"omni_{first_month}.parquet", "preprocessed OMNI")
    assert_any(
        available_goes_monthly_artifacts(preprocess_root / "goes_mag", first_month),
        "preprocessed GOES MAG",
    )
    assert_any(
        available_goes_monthly_artifacts(preprocess_root / "goes_xrs", first_month),
        "preprocessed GOES XRS",
    )
    assert_exists(
        preprocess_root / "swarm_chaos" / "A" / year / f"swarm_A_{first_month}_1min_chaos.parquet",
        "preprocessed Swarm CHAOS A",
    )
    assert_exists(
        preprocess_root / "supermag" / "ABK" / year / f"supermag_ABK_{first_month}.parquet",
        "preprocessed SuperMAG ABK",
    )


def validate_cleanfused_inputs(fusion_root: Path) -> None:
    assert_any(fusion_root.rglob("station_time_master_*.parquet"), "fusion stage input")


def validate_targets_inputs(clean_fused_root: Path) -> None:
    assert_any(
        clean_fused_root.rglob("station_time_reduced_plus_target_*.parquet"),
        "clean fused stage input",
    )


def validate_features_inputs(targets_root: Path) -> None:
    assert_exists(targets_root / "station_thresholds.csv", "threshold artifact")
    assert_any((targets_root / "labeled").rglob("station_time_labeled_*.parquet"), "labeled target artifact")


def run_evaluation_import(
    model_root: Path,
    output_root: Path,
    models: list[str],
    targets: list[str],
    splits: list[str],
    force: bool,
) -> None:
    from src.evaluation import evaluate_model_target_station as eval_mod

    eval_mod.MODEL_SPECS = {
        "climatology": {
            "pred_root": model_root / "climatology",
            "splits": ["val", "test"],
            "prediction_pattern": "{target}/predictions/{split}_predictions.parquet",
        },
        "logistic_regression": {
            "pred_root": model_root / "logistic_regression",
            "splits": ["train", "val", "test"],
            "prediction_pattern": "{target}/predictions/{split}_predictions.parquet",
        },
    }

    ns = argparse.Namespace(
        output_root=output_root,
        models=models,
        targets=targets,
        splits=splits,
        min_rows_per_group=1,
        min_positive_events=0,
        force=force,
    )

    if output_root.exists() and not force:
        print(f"[info] output exists: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    selected_models = eval_mod.resolve_models(ns)
    selected_targets = eval_mod.resolve_targets(ns)
    all_rows: list[dict] = []
    missing_files: list[str] = []

    for model_name in selected_models:
        selected_splits = eval_mod.resolve_splits(ns, model_name)
        for target in selected_targets:
            for split in selected_splits:
                pred_path = eval_mod.prediction_path(model_name, target, split)
                if not pred_path.exists():
                    missing_files.append(str(pred_path))
                    raise FileNotFoundError(f"Missing prediction file for evaluation: {pred_path}")

                df = eval_mod.read_predictions(pred_path)
                df = eval_mod.normalize_prediction_columns(df, target=target, path=pred_path)
                rows = eval_mod.evaluate_prediction_file(
                    df,
                    model_name=model_name,
                    target=target,
                    split=split,
                    min_rows_per_group=1,
                    min_positive_events=0,
                )
                all_rows.extend(rows)
                print(
                    f"[ok] model={model_name} target={target} split={split} "
                    f"stations_evaluated={len(rows)}"
                )

    if not all_rows:
        raise ValueError("No evaluation rows produced.")

    long_df = (
        pd.DataFrame(all_rows)
        .sort_values(["model", "target", "split", "station"])
        .reset_index(drop=True)
    )
    pivot_df = eval_mod.build_pivot(long_df)

    long_path = output_root / "target_station_metrics_long.csv"
    pivot_path = output_root / "target_station_metrics_pivot.csv"
    run_config_path = output_root / "run_config.json"

    long_df.to_csv(long_path, index=False)
    pivot_df.to_csv(pivot_path, index=False)
    run_config_path.write_text(
        json.dumps(
            {
                "models": selected_models,
                "targets": selected_targets,
                "requested_splits": splits,
                "missing_prediction_files": missing_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()

    data_root = args.data_root.resolve()
    required_root = Path("data/test").resolve()
    if data_root != required_root:
        raise ValueError(f"Smoke test is restricted to {required_root}, received --data-root={data_root}")

    models = [model.strip() for model in args.models]
    bad_models = sorted(set(models) - SUPPORTED_MODELS)
    if bad_models:
        raise ValueError(f"Unsupported smoke-test models requested: {bad_models}")

    bad_targets = sorted(set(args.targets) - set(CANONICAL_TARGETS))
    if bad_targets:
        raise ValueError(f"Unsupported targets requested: {bad_targets}")

    start_date = parse_date(args.start_date)
    end_date = parse_date(args.end_date)
    if start_date > end_date:
        raise ValueError("--start-date must be <= --end-date")

    months = args.months if args.months else infer_month_tokens(start_date, end_date)
    validate_month_tokens(months)

    first_month = months[0]
    year = first_month[:4]

    raw_root = data_root / "raw"
    clean_interim_root = data_root / "clean" / "interim"
    preprocess_root = data_root / "preprocess"
    fusion_root = data_root / "fusion"
    clean_fused_root = data_root / "clean" / "fused"
    targets_root = data_root / "targets"
    features_root = data_root / "features"
    dataset_root = data_root / "dataset"
    model_root = data_root / "models"
    evaluation_root = data_root / "evaluation"

    split_config_json = write_split_config(data_root, months)
    assert_exists(split_config_json, "split config")

    raw_goes_mag_sats: list[str] = []
    raw_goes_xrs_sats: list[str] = []

    stage("input validation")
    if args.start_level == "raw":
        raw_goes_mag_sats, raw_goes_xrs_sats = validate_raw_inputs(raw_root)
    elif args.start_level == "fusion":
        validate_fusion_inputs(preprocess_root, first_month)
    elif args.start_level == "cleanfused":
        validate_cleanfused_inputs(fusion_root)
    elif args.start_level == "targets":
        validate_targets_inputs(clean_fused_root)
    elif args.start_level == "features":
        validate_features_inputs(targets_root)
    else:
        raise ValueError(f"Unsupported --start-level: {args.start_level}")

    if args.start_level == "raw":
        stage("stage 2: clean interim")
        run_command(
            [
                sys.executable,
                "-m",
                "src.clean.interim.supermag",
                "--input-dir",
                str(raw_root / "supermag"),
                "--output-dir",
                str(clean_interim_root / "supermag"),
                "--clean-type",
                "monthly",
                "--force",
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.clean.interim.omni",
                "--input-dir",
                str(raw_root / "omni"),
                "--output-dir",
                str(clean_interim_root / "omni"),
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.clean.interim.swarm",
                "--input-dir",
                str(raw_root / "swarm"),
                "--output-dir",
                str(clean_interim_root / "swarm"),
                "--clean-type",
                "monthly",
                "--force",
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.clean.interim.goes_mag",
                "--raw-dir",
                str(raw_root / "goes_mag"),
                "--output-dir",
                str(clean_interim_root / "goes_mag"),
                "--satellites",
                *raw_goes_mag_sats,
                "--start-date",
                args.start_date,
                "--end-date",
                args.end_date,
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.clean.interim.goes_xrs",
                "--raw-dir",
                str(raw_root / "goes_xrs"),
                "--output-dir",
                str(clean_interim_root / "goes_xrs"),
                "--satellites",
                *raw_goes_xrs_sats,
                "--start-date",
                args.start_date,
                "--end-date",
                args.end_date,
            ]
        )

        assert_exists(clean_interim_root / "omni" / year / f"omni_{first_month}.parquet", "interim OMNI artifact")
        for sat in SWARM_SATS:
            assert_exists(
                clean_interim_root / "swarm" / sat / year / f"swarm_{sat}_{first_month}.parquet",
                f"interim Swarm {sat}",
            )
        assert_any(
            available_goes_monthly_artifacts(clean_interim_root / "goes_mag", first_month),
            "interim GOES MAG",
        )
        assert_any(
            available_goes_monthly_artifacts(clean_interim_root / "goes_xrs", first_month),
            "interim GOES XRS",
        )
        assert_exists(
            clean_interim_root / "supermag" / "ABK" / year / f"supermag_ABK_{first_month}.parquet",
            "interim SuperMAG ABK",
        )

        stage("stage 3: preprocess")
        run_command(
            [
                sys.executable,
                "-m",
                "src.preprocess.supermag",
                "--input-root",
                str(clean_interim_root / "supermag"),
                "--output-root",
                str(preprocess_root / "supermag"),
                "--stations",
                *SUPERMAG_STATIONS,
                "--start-date",
                args.start_date,
                "--end-date",
                args.end_date,
                "--force",
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.preprocess.omni",
                "--input-root",
                str(clean_interim_root / "omni"),
                "--output-root",
                str(preprocess_root / "omni"),
                "--start-date",
                args.start_date,
                "--end-date",
                args.end_date,
                "--force",
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.preprocess.goes_mag",
                "--input-root",
                str(clean_interim_root / "goes_mag"),
                "--output-root",
                str(preprocess_root / "goes_mag"),
                "--satellites",
                *raw_goes_mag_sats,
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.preprocess.goes_xrs",
                "--input-root",
                str(clean_interim_root / "goes_xrs"),
                "--output-root",
                str(preprocess_root / "goes_xrs"),
                "--satellites",
                *raw_goes_xrs_sats,
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.preprocess.swarm_1min",
                "--input-dir",
                str(clean_interim_root / "swarm"),
                "--output-dir",
                str(preprocess_root / "swarm_1min"),
                "--force",
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.preprocess.swarm_chaos",
                "--input-dir",
                str(preprocess_root / "swarm_1min"),
                "--output-dir",
                str(preprocess_root / "swarm_chaos"),
                "--force",
            ]
        )

        validate_fusion_inputs(preprocess_root, first_month)

    if args.start_level in {"raw", "fusion"}:
        stage("stage 4: fusion")
        run_command(
            [
                sys.executable,
                "-m",
                "src.fusion.data_fusion",
                "--supermag-root",
                str(preprocess_root / "supermag"),
                "--omni-root",
                str(preprocess_root / "omni"),
                "--goes-xrs-root",
                str(preprocess_root / "goes_xrs"),
                "--goes-mag-root",
                str(preprocess_root / "goes_mag"),
                "--swarm-root",
                str(preprocess_root / "swarm_chaos"),
                "--output-root",
                str(fusion_root),
                "--months",
                *months,
                "--start-date",
                args.start_date,
                "--end-date",
                args.end_date,
                "--force",
            ]
        )
        validate_cleanfused_inputs(fusion_root)

    if args.start_level in {"raw", "fusion", "cleanfused"}:
        stage("stage 5: clean fused")
        run_command(
            [
                sys.executable,
                "-m",
                "src.clean.fused.clean_fused_station_times",
                "--input-dir",
                str(fusion_root),
                "--output-dir",
                str(clean_fused_root),
                "--force",
            ]
        )
        validate_targets_inputs(clean_fused_root)

    if args.start_level in {"raw", "fusion", "cleanfused", "targets"}:
        stage("stage 6: thresholds and targets")
        run_command(
            [
                sys.executable,
                "-m",
                "src.targets.build_station_thresholds",
                "--input-dir",
                str(clean_fused_root),
                "--output-csv",
                str(targets_root / "station_thresholds.csv"),
                "--train-start-year",
                year,
                "--train-end-year",
                year,
                "--months",
                months[0],
                months[1],
                "--force",
            ]
        )
        run_command(
            [
                sys.executable,
                "-m",
                "src.targets.attach_station_targets",
                "--input-dir",
                str(clean_fused_root),
                "--output-dir",
                str(targets_root / "labeled"),
                "--thresholds-csv",
                str(targets_root / "station_thresholds.csv"),
                "--months",
                *months,
                "--force",
            ]
        )
        validate_features_inputs(targets_root)

    if args.start_level in {"raw", "fusion", "cleanfused", "targets", "features"}:
        stage("stage 7: feature regimes")
        run_command(
            [
                sys.executable,
                "-m",
                "src.features.build_feature_regimes",
                "--input-root",
                str(targets_root / "labeled"),
                "--output-root",
                str(features_root),
                "--months",
                *months,
                "--force",
            ]
        )
        assert_any(features_root.rglob("station_time_features_*.parquet"), "feature artifact")

        stage("stage 8: dataset build")
        run_command(
            [
                sys.executable,
                "-m",
                "src.dataset.build_ml_dataset",
                "--input-root",
                str(features_root),
                "--output-root",
                str(dataset_root),
                "--months",
                *months,
                "--split-by",
                "date",
                "--split-config-json",
                str(split_config_json),
                "--drop-missing-targets",
                "--force",
            ]
        )

        assert_exists(split_config_json, "dataset split config")
        first_target = args.targets[0]
        assert_exists(dataset_root / first_target / "train.parquet", "dataset train artifact")
        assert_exists(dataset_root / first_target / "val.parquet", "dataset val artifact")
        assert_exists(dataset_root / first_target / "test.parquet", "dataset test artifact")

        stage("stage 9: modeling")
        if "climatology" in models:
            run_command(
                [
                    sys.executable,
                    "-m",
                    "src.models.baselines.climatology",
                    "--data-root",
                    str(dataset_root),
                    "--output-root",
                    str(model_root / "climatology"),
                    "--targets",
                    *args.targets,
                    "--force",
                ]
            )
            assert_exists(model_root / "climatology" / "all_targets_summary.csv", "climatology summary")

        if "logistic_regression" in models:
            run_command(
                [
                    sys.executable,
                    "-m",
                    "src.models.classification.logistic_regression",
                    "--data-root",
                    str(dataset_root),
                    "--output-root",
                    str(model_root / "logistic_regression"),
                    "--targets",
                    *args.targets,
                    "--force",
                ]
            )
            assert_exists(
                model_root / "logistic_regression" / "summary_metrics.csv",
                "logistic summary",
            )

        stage("stage 10-11: evaluation")
        run_evaluation_import(
            model_root=model_root,
            output_root=evaluation_root,
            models=models,
            targets=args.targets,
            splits=args.splits,
            force=args.force,
        )

        assert_exists(evaluation_root / "target_station_metrics_long.csv", "evaluation long summary")
        assert_exists(evaluation_root / "target_station_metrics_pivot.csv", "evaluation pivot summary")

    print(
        f"[SUCCESS] Smoke test completed from start-level={args.start_level} "
        f"using data/test/ over 4 months."
    )


if __name__ == "__main__":
    main()



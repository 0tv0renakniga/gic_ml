#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_ROOT = Path("data/interim/supermag")
DEFAULT_OUTPUT_ROOT = Path("data/preprocessed/supermag")

FILE_RE = re.compile(r"supermag_([A-Z0-9]{3})_(\d{6})\.parquet$")

COMPONENT_COLS = [
    "dbn_nez_nt",
    "dbe_nez_nt",
    "dbz_nez_nt",
    "dbn_geo_nt",
    "dbe_geo_nt",
    "dbz_geo_nt",
]

META_COLS = [
    "ext_sec",
    "glon_deg",
    "glat_deg",
    "mlt_hour",
    "mcolat_deg",
    "decl_deg",
    "sza_deg",
]

DROP_COLUMNS_IF_PRESENT = [
    "source_url",
    "source_file",
]


def collect_files(root: Path, stations: list[str] | None) -> list[Path]:
    files = sorted(root.rglob("supermag_*.parquet"))
    if stations:
        keep = {s.upper() for s in stations}
        files = [p for p in files if p.parent.parent.name.upper() in keep]
    return files


def parse_station_yyyymm(path: Path) -> tuple[str, str] | None:
    match = FILE_RE.match(path.name)
    if not match:
        return None
    return match.group(1), match.group(2)


def ensure_station(df: pd.DataFrame, station_hint: str) -> pd.DataFrame:
    if "station" in df.columns:
        df["station"] = df["station"].astype(str).str.upper()
        return df
    if "source_station" in df.columns:
        df["station"] = df["source_station"].astype(str).str.upper()
        return df
    df["station"] = station_hint.upper()
    return df


def minute_reindex(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["has_observation"] = True
    full_index = pd.date_range(
        df["timestamp"].min().floor("min"),
        df["timestamp"].max().floor("min"),
        freq="1min",
        tz="UTC",
    )
    out = df.set_index("timestamp").reindex(full_index)
    out.index.name = "timestamp"
    out = out.reset_index()
    out["station"] = out["station"].ffill().bfill()
    out["has_observation"] = out["has_observation"].eq(True)
    return out


def add_validity_flags(df: pd.DataFrame) -> pd.DataFrame:
    for col in COMPONENT_COLS + META_COLS:
        if col not in df.columns:
            df[col] = np.nan

    df["nez_valid"] = df[["dbn_nez_nt", "dbe_nez_nt", "dbz_nez_nt"]].notna().all(axis=1)
    df["geo_valid"] = df[["dbn_geo_nt", "dbe_geo_nt", "dbz_geo_nt"]].notna().all(axis=1)
    df["supermag_valid"] = df["nez_valid"] | df["geo_valid"]

    # Prefer NEZ components for downstream modeling while preserving both frames.
    df["dbn_nt"] = np.where(df["nez_valid"], df["dbn_nez_nt"], df["dbn_geo_nt"])
    df["dbe_nt"] = np.where(df["nez_valid"], df["dbe_nez_nt"], df["dbe_geo_nt"])
    df["dbz_nt"] = np.where(df["nez_valid"], df["dbz_nez_nt"], df["dbz_geo_nt"])

    df["preferred_frame"] = np.where(
        df["nez_valid"],
        "nez",
        np.where(df["geo_valid"], "geo", pd.NA),
    )

    df["dbn_missing"] = df["dbn_nt"].isna()
    df["dbe_missing"] = df["dbe_nt"].isna()
    df["dbz_missing"] = df["dbz_nt"].isna()
    return df


def standardize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    float_cols = COMPONENT_COLS + META_COLS + ["dbn_nt", "dbe_nt", "dbz_nt"]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    bool_cols = [
        "has_observation",
        "nez_valid",
        "geo_valid",
        "supermag_valid",
        "dbn_missing",
        "dbe_missing",
        "dbz_missing",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype("boolean")

    if "preferred_frame" in df.columns:
        df["preferred_frame"] = df["preferred_frame"].astype("string")
    return df


def apply_date_filter(df: pd.DataFrame, start_date: str | None, end_date: str | None) -> pd.DataFrame:
    if start_date:
        start_ts = pd.Timestamp(start_date, tz="UTC")
        df = df[df["timestamp"] >= start_ts]
    if end_date:
        end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)
        df = df[df["timestamp"] <= end_ts]
    return df


def preprocess_file(
    path: Path,
    output_root: Path,
    *,
    reindex_minutely: bool,
    start_date: str | None,
    end_date: str | None,
    force: bool,
) -> Path | None:
    parsed = parse_station_yyyymm(path)
    if not parsed:
        print(f"skip (unexpected filename): {path}")
        return None
    station_hint, yyyymm = parsed
    year = yyyymm[:4]

    out_dir = output_root / station_hint / year
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"supermag_{station_hint}_{yyyymm}.parquet"
    if out_path.exists() and not force:
        print(f"skip (exists): {out_path}")
        return out_path

    df = pd.read_parquet(path).copy()
    df = ensure_station(df, station_hint)

    if "timestamp" not in df.columns:
        raise ValueError(f"missing timestamp column in {path}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    df = apply_date_filter(df, start_date, end_date)
    if df.empty:
        print(f"skip (empty after date filter): {path}")
        return None

    for col in DROP_COLUMNS_IF_PRESENT:
        if col in df.columns:
            df = df.drop(columns=col)

    keep = ["timestamp", "station"] + [c for c in COMPONENT_COLS + META_COLS if c in df.columns]
    df = df[keep]
    df = df.sort_values("timestamp").drop_duplicates(subset=["station", "timestamp"], keep="last")

    if reindex_minutely:
        df = minute_reindex(df)
    else:
        df["has_observation"] = True

    df = add_validity_flags(df)
    df = standardize_dtypes(df)

    ordered = [
        "timestamp",
        "station",
        "has_observation",
        "dbn_nt",
        "dbe_nt",
        "dbz_nt",
        "preferred_frame",
        "supermag_valid",
        "nez_valid",
        "geo_valid",
        "dbn_missing",
        "dbe_missing",
        "dbz_missing",
        "dbn_nez_nt",
        "dbe_nez_nt",
        "dbz_nez_nt",
        "dbn_geo_nt",
        "dbe_geo_nt",
        "dbz_geo_nt",
        "ext_sec",
        "glon_deg",
        "glat_deg",
        "mlt_hour",
        "mcolat_deg",
        "decl_deg",
        "sza_deg",
    ]
    ordered = [c for c in ordered if c in df.columns]
    df = df[ordered].reset_index(drop=True)

    df.to_parquet(out_path, index=False)
    print(
        f"wrote {out_path} | rows={len(df)} | "
        f"start={df['timestamp'].min()} | end={df['timestamp'].max()}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess interim SuperMAG parquet files.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--stations",
        nargs="*",
        default=None,
        help="Optional station filters like YKC MEA SOD ABK",
    )
    parser.add_argument(
        "--reindex-minutely",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reindex each station-month to 1-minute cadence over observed bounds.",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Optional inclusive start date YYYY-MM-DD")
    parser.add_argument("--end-date", type=str, default=None, help="Optional inclusive end date YYYY-MM-DD")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    files = collect_files(args.input_root, args.stations)
    if not files:
        print("No interim SuperMAG parquet files found.")
        return

    written = 0
    for path in files:
        try:
            out = preprocess_file(
                path,
                args.output_root,
                reindex_minutely=args.reindex_minutely,
                start_date=args.start_date,
                end_date=args.end_date,
                force=args.force,
            )
            if out is not None:
                written += 1
        except Exception as exc:
            print(f"failed preprocessing {path}: {exc}")

    print(f"\nDone. Wrote {written} files.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl


DEFAULT_INPUT_ROOT = Path("data/fused/station_time_master")
DEFAULT_OUTPUT_ROOT = Path("data/features/engineered")

LAG_MINUTES = [1, 5, 10, 30, 60, 120]
ROLL_WINDOWS = [5, 10, 30, 60]
FORECAST_HORIZON_MIN = 60

LOOKBACK_MIN = max(max(LAG_MINUTES), max(ROLL_WINDOWS))
LOOKAHEAD_MIN = FORECAST_HORIZON_MIN

LAG_BASE_COLS = [
    "bz_gsm_nT",
    "bt_nT",
    "speed_km_s",
    "flow_pressure_nPa",
    "proton_density_n_cc",
    "xrs_xrsa_flux",
    "xrs_xrsb_flux",
    "xrs_flux_ratio",
    "gmag_b_gsm_x",
    "gmag_b_gsm_y",
    "gmag_b_gsm_z",
    "gic_proxy",
    "abs_dbdt_nt_per_min",
]

ROLL_BASE_COLS = [
    "bz_gsm_nT",
    "speed_km_s",
    "flow_pressure_nPa",
    "gic_proxy",
    "abs_dbdt_nt_per_min",
]

FRESHNESS_ALIAS_MAP = {
    "omni_freshness_min": "time_since_last_valid_omni_min",
    "goes_xrs_freshness_min": "time_since_last_valid_goes_xrs_min",
    "goes_mag_freshness_min": "time_since_last_valid_goes_mag_min",
    "swarm_freshness_min": "time_since_last_swarm_obs_min",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leakage-safe engineered features from fused station-time tables with Polars."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--months", nargs="*", default=None, help="Optional YYYYMM filters.")
    parser.add_argument("--start-date", type=str, default=None, help="Optional inclusive start date YYYY-MM-DD.")
    parser.add_argument("--end-date", type=str, default=None, help="Optional inclusive end date YYYY-MM-DD.")
    parser.add_argument(
        "--event-threshold",
        type=float,
        default=2.0,
        help="Threshold for y_event_t_plus_60 based on y_gic_proxy_t_plus_60.",
    )
    parser.add_argument(
        "--drop-missing-target",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows with unavailable t+60 targets.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    return parser.parse_args()


def discover_files(input_root: Path, months: list[str] | None) -> list[Path]:
    files = sorted(input_root.rglob("station_time_master_*.parquet"))
    if months:
        keep = set(months)
        files = [p for p in files if p.stem.split("_")[-1] in keep]
    return files


def parse_month_bounds(yyyymm: str) -> tuple[datetime, datetime]:
    year = int(yyyymm[:4])
    month = int(yyyymm[4:6])
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    return start, end


def month_range(start: datetime, end: datetime) -> list[str]:
    months: list[str] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append(f"{y:04d}{m:02d}")
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return months


def available_months(files: list[Path], start_date: str | None, end_date: str | None) -> list[str]:
    if not files:
        raise FileNotFoundError("No fused input parquet files found for feature engineering.")

    file_months = sorted({p.stem.split("_")[-1] for p in files})
    if start_date is None and end_date is None:
        return file_months

    start = (
        datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        if start_date
        else parse_month_bounds(file_months[0])[0]
    )
    end = (
        datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
        if end_date
        else (parse_month_bounds(file_months[-1])[1] - timedelta(minutes=1))
    )

    keep = set(month_range(start, end))
    return [m for m in file_months if m in keep]

def scan_input_file(path: Path) -> pl.LazyFrame:
    lf = pl.scan_parquet(str(path))
    schema_names = set(lf.collect_schema().names())

    if "timestamp" not in schema_names:
        raise ValueError(f"Expected timestamp column in fused parquet file: {path}")
    if "station" not in schema_names:
        raise ValueError(f"Expected station column in fused parquet file: {path}")

    return (
        lf.with_columns(
            pl.col("timestamp").cast(
                pl.Datetime(time_unit="us", time_zone="UTC"),
                strict=False,
            ).alias("timestamp"),
            pl.col("station").cast(pl.Utf8, strict=False).str.to_uppercase().alias("station"),
        )
        .filter(pl.col("timestamp").is_not_null() & pl.col("station").is_not_null())
    )

def month_to_date(yyyymm: str) -> datetime:
    year = int(yyyymm[:4])
    month = int(yyyymm[4:6])
    return datetime(year, month, 1, tzinfo=timezone.utc)


def month_id_from_path(path: Path) -> str:
    return path.stem.split("_")[-1]


def needed_buffer_months(yyyymm: str) -> list[str]:
    month_start, month_end = parse_month_bounds(yyyymm)
    buffered_start = month_start - timedelta(minutes=LOOKBACK_MIN)
    buffered_end = month_end + timedelta(minutes=LOOKAHEAD_MIN)

    start_month = datetime(buffered_start.year, buffered_start.month, 1, tzinfo=timezone.utc)
    end_anchor = datetime(buffered_end.year, buffered_end.month, 1, tzinfo=timezone.utc)

    return month_range(start_month, end_anchor)


def build_month_lazyframe(all_files: list[Path], yyyymm: str) -> pl.LazyFrame:
    needed = set(needed_buffer_months(yyyymm))
    month_files = [p for p in all_files if month_id_from_path(p) in needed]

    if not month_files:
        raise FileNotFoundError(f"No input parquet files found for buffered month {yyyymm}")

    lfs = [scan_input_file(path) for path in month_files]
    return pl.concat(lfs, how="diagonal_relaxed")


def add_time_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())

    ut_hour = pl.col("timestamp").dt.hour().cast(pl.Float64) + pl.col("timestamp").dt.minute().cast(pl.Float64) / 60.0
    doy = pl.col("timestamp").dt.ordinal_day().cast(pl.Float64)

    exprs: list[pl.Expr] = [
        (ut_hour * (2.0 * np.pi / 24.0)).sin().cast(pl.Float32).alias("ut_hour_sin"),
        (ut_hour * (2.0 * np.pi / 24.0)).cos().cast(pl.Float32).alias("ut_hour_cos"),
        (doy * (2.0 * np.pi / 366.0)).sin().cast(pl.Float32).alias("doy_sin"),
        (doy * (2.0 * np.pi / 366.0)).cos().cast(pl.Float32).alias("doy_cos"),
    ]

    if "mlt_hour" in schema_names:
        mlt = pl.col("mlt_hour").cast(pl.Float64, strict=False)
        exprs.extend(
            [
                (mlt * (2.0 * np.pi / 24.0)).sin().cast(pl.Float32).alias("mlt_sin"),
                (mlt * (2.0 * np.pi / 24.0)).cos().cast(pl.Float32).alias("mlt_cos"),
            ]
        )
    else:
        exprs.extend(
            [
                pl.lit(None).cast(pl.Float32).alias("mlt_sin"),
                pl.lit(None).cast(pl.Float32).alias("mlt_cos"),
            ]
        )

    return lf.with_columns(exprs)


def add_physics_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())

    def num(col: str) -> pl.Expr:
        if col in schema_names:
            return pl.col(col).cast(pl.Float64, strict=False)
        return pl.lit(None).cast(pl.Float64)

    bz = num("bz_gsm_nT")
    by = num("by_gsm_nT")
    bt = num("bt_nT")
    v = num("speed_km_s")
    p = num("flow_pressure_nPa")

    theta = pl.arctan2(by, bz)
    sin_half = (theta.abs() / 2.0).sin()
    newell = (
        v.clip(lower_bound=0.0).pow(4.0 / 3.0)
        * bt.clip(lower_bound=0.0).pow(2.0 / 3.0)
        * sin_half.clip(lower_bound=0.0, upper_bound=1.0).pow(8.0 / 3.0)
    )

    return lf.with_columns(
        [
            (-bz).clip(lower_bound=0.0).cast(pl.Float32).alias("bz_south_nT"),
            (-1.0 * v * bz * 1e-3).cast(pl.Float32).alias("ey_mV_m"),
            p.clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log1p_flow_pressure_nPa"),
            newell.cast(pl.Float32).alias("newell_phi"),
        ]
    )


def add_lag_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())
    exprs: list[pl.Expr] = []

    for col in LAG_BASE_COLS:
        if col not in schema_names:
            continue
        base = pl.col(col).cast(pl.Float32, strict=False)
        for lag in LAG_MINUTES:
            exprs.append(base.shift(lag).over("station").alias(f"{col}_lag{lag}m"))

    return lf.with_columns(exprs) if exprs else lf


def add_rolling_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())
    exprs: list[pl.Expr] = []

    for col in ROLL_BASE_COLS:
        if col not in schema_names:
            continue

        past = pl.col(col).cast(pl.Float64, strict=False).shift(1).over("station")
        past_abs = past.abs()

        for window in ROLL_WINDOWS:
            exprs.extend(
                [
                    past.rolling_mean(window_size=window, min_samples=1)
                    .over("station")
                    .cast(pl.Float32)
                    .alias(f"{col}_rollmean_{window}m"),
                    past.rolling_std(window_size=window, min_samples=1, ddof=1)
                    .over("station")
                    .cast(pl.Float32)
                    .alias(f"{col}_rollstd_{window}m"),
                    past.rolling_min(window_size=window, min_samples=1)
                    .over("station")
                    .cast(pl.Float32)
                    .alias(f"{col}_rollmin_{window}m"),
                    past.rolling_max(window_size=window, min_samples=1)
                    .over("station")
                    .cast(pl.Float32)
                    .alias(f"{col}_rollmax_{window}m"),
                    past_abs.rolling_max(window_size=window, min_samples=1)
                    .over("station")
                    .cast(pl.Float32)
                    .alias(f"{col}_rollabsmax_{window}m"),
                ]
            )

    return lf.with_columns(exprs) if exprs else lf


def add_freshness_aliases(lf: pl.LazyFrame) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())
    exprs = [
        pl.col(src).cast(pl.Float32, strict=False).alias(dst)
        for src, dst in FRESHNESS_ALIAS_MAP.items()
        if src in schema_names and dst not in schema_names
    ]
    return lf.with_columns(exprs) if exprs else lf


def add_targets(lf: pl.LazyFrame, event_threshold: float) -> pl.LazyFrame:
    schema_names = set(lf.collect_schema().names())
    if "gic_proxy" not in schema_names:
        raise ValueError("Expected gic_proxy column in fused data for label generation.")

    expected_target_time = pl.col("timestamp") + pl.duration(minutes=FORECAST_HORIZON_MIN)
    actual_target_time = pl.col("timestamp").shift(-FORECAST_HORIZON_MIN).over("station")
    raw_target = pl.col("gic_proxy").cast(pl.Float32, strict=False).shift(-FORECAST_HORIZON_MIN).over("station")
    valid_horizon = actual_target_time.eq(expected_target_time)
    safe_target = pl.when(valid_horizon).then(raw_target).otherwise(None)

    return lf.with_columns(
        [
            safe_target.cast(pl.Float32).alias("y_gic_proxy_t_plus_60"),
            expected_target_time.alias("target_time"),
            pl.when(safe_target.is_null())
            .then(None)
            .when(safe_target >= event_threshold)
            .then(True)
            .otherwise(False)
            .alias("y_event_t_plus_60"),
            pl.lit(FORECAST_HORIZON_MIN).cast(pl.Int16).alias("forecast_horizon_min"),
        ]
    )


def write_month(
    month_df: pl.DataFrame,
    month_start: datetime,
    output_root: Path,
    force: bool,
) -> bool:
    if month_df.is_empty():
        return False

    yyyymm = month_start.strftime("%Y%m")
    year = yyyymm[:4]
    out_dir = output_root / year
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"features_{yyyymm}.parquet"

    if out_path.exists() and not force:
        print(f"skip (exists): {out_path}")
        return False

    month_df = month_df.sort(["station", "timestamp"])
    month_df.write_parquet(out_path)
    print(f"wrote {out_path} rows={month_df.height}")
    return True

def process_month(
    all_files: list[Path],
    yyyymm: str,
    output_root: Path,
    event_threshold: float,
    drop_missing_target: bool,
    force: bool,
) -> bool:
    month_start, month_end = parse_month_bounds(yyyymm)
    buffered_start = month_start - timedelta(minutes=LOOKBACK_MIN)
    buffered_end = month_end + timedelta(minutes=LOOKAHEAD_MIN)

    month_lf = build_month_lazyframe(all_files, yyyymm)

    lf = (
        month_lf
        .filter((pl.col("timestamp") >= buffered_start) & (pl.col("timestamp") < buffered_end))
        .sort(["station", "timestamp"])
        .pipe(add_time_features)
        .pipe(add_physics_features)
        .pipe(add_lag_features)
        .pipe(add_rolling_features)
        .pipe(add_freshness_aliases)
        .pipe(add_targets, event_threshold=event_threshold)
    )

    if drop_missing_target:
        lf = lf.filter(pl.col("y_gic_proxy_t_plus_60").is_not_null())

    lf = lf.filter((pl.col("timestamp") >= month_start) & (pl.col("timestamp") < month_end))

    month_df = lf.collect(engine="streaming")
    return write_month(month_df, month_start, output_root, force)

def main() -> None:
    args = parse_args()
    files = discover_files(args.input_root, args.months)
    months = available_months(files, args.start_date, args.end_date)

    written = 0
    for yyyymm in months:
        if process_month(
            all_files=files,
            yyyymm=yyyymm,
            output_root=args.output_root,
            event_threshold=args.event_threshold,
            drop_missing_target=args.drop_missing_target,
            force=args.force,
        ):
            written += 1

    print(f"\nDone. Wrote {written} feature monthly files.")


if __name__ == "__main__":
    main()

"""

#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT_ROOT = Path("data/fused/station_time_master")
DEFAULT_OUTPUT_ROOT = Path("data/features/engineered")

LAG_MINUTES = [1, 5, 10, 30, 60, 120]
ROLL_WINDOWS = [5, 10, 30, 60]
FORECAST_HORIZON_MIN = 60

LAG_BASE_COLS = [
    "bz_gsm_nT",
    "bt_nT",
    "speed_km_s",
    "flow_pressure_nPa",
    "proton_density_n_cc",
    "xrs_xrsa_flux",
    "xrs_xrsb_flux",
    "xrs_flux_ratio",
    "gmag_b_gsm_x",
    "gmag_b_gsm_y",
    "gmag_b_gsm_z",
    "gic_proxy",
    "abs_dbdt_nt_per_min",
]

ROLL_BASE_COLS = [
    "bz_gsm_nT",
    "speed_km_s",
    "flow_pressure_nPa",
    "gic_proxy",
    "abs_dbdt_nt_per_min",
]

FRESHNESS_ALIAS_MAP = {
    "omni_freshness_min": "time_since_last_valid_omni_min",
    "goes_xrs_freshness_min": "time_since_last_valid_goes_xrs_min",
    "goes_mag_freshness_min": "time_since_last_valid_goes_mag_min",
    "swarm_freshness_min": "time_since_last_swarm_obs_min",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leakage-safe engineered features from fused station-time tables."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--months", nargs="*", default=None, help="Optional YYYYMM filters.")
    parser.add_argument("--start-date", type=str, default=None, help="Optional inclusive start date YYYY-MM-DD.")
    parser.add_argument("--end-date", type=str, default=None, help="Optional inclusive end date YYYY-MM-DD.")
    parser.add_argument(
        "--event-threshold",
        type=float,
        default=2.0,
        help="Threshold for y_event_t_plus_60 based on y_gic_proxy_t_plus_60.",
    )
    parser.add_argument(
        "--drop-missing-target",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows with unavailable t+60 targets.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    return parser.parse_args()


def discover_files(input_root: Path, months: list[str] | None) -> list[Path]:
    files = sorted(input_root.rglob("station_time_master_*.parquet"))
    if months:
        keep = set(months)
        files = [p for p in files if p.stem.split("_")[-1] in keep]
    return files


def load_fused(files: list[Path], start_date: str | None, end_date: str | None) -> pd.DataFrame:
    if not files:
        raise FileNotFoundError("No fused input parquet files found for feature engineering.")
    frames = [pd.read_parquet(path) for path in files]
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp", "station"]).copy()
    out["station"] = out["station"].astype(str).str.upper()

    if start_date:
        out = out[out["timestamp"] >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)
        out = out[out["timestamp"] <= end_ts]

    out = out.sort_values(["station", "timestamp"]).reset_index(drop=True)
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    ut_hour = ts.dt.hour + ts.dt.minute / 60.0
    doy = ts.dt.dayofyear.astype("float32")

    new_cols: dict[str, pd.Series] = {
        "ut_hour_sin": pd.Series(np.sin(2.0 * np.pi * ut_hour / 24.0), index=df.index, dtype="float32"),
        "ut_hour_cos": pd.Series(np.cos(2.0 * np.pi * ut_hour / 24.0), index=df.index, dtype="float32"),
        "doy_sin": pd.Series(np.sin(2.0 * np.pi * doy / 366.0), index=df.index, dtype="float32"),
        "doy_cos": pd.Series(np.cos(2.0 * np.pi * doy / 366.0), index=df.index, dtype="float32"),
    }

    if "mlt_hour" in df.columns:
        mlt = pd.to_numeric(df["mlt_hour"], errors="coerce")
        new_cols["mlt_sin"] = pd.Series(np.sin(2.0 * np.pi * mlt / 24.0), index=df.index, dtype="float32")
        new_cols["mlt_cos"] = pd.Series(np.cos(2.0 * np.pi * mlt / 24.0), index=df.index, dtype="float32")
    else:
        new_cols["mlt_sin"] = pd.Series(np.nan, index=df.index, dtype="float32")
        new_cols["mlt_cos"] = pd.Series(np.nan, index=df.index, dtype="float32")

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    bz = pd.to_numeric(df.get("bz_gsm_nT"), errors="coerce")
    by = pd.to_numeric(df.get("by_gsm_nT"), errors="coerce")
    bt = pd.to_numeric(df.get("bt_nT"), errors="coerce")
    v = pd.to_numeric(df.get("speed_km_s"), errors="coerce")
    p = pd.to_numeric(df.get("flow_pressure_nPa"), errors="coerce")

    theta = np.arctan2(by, bz)
    sin_half = np.sin(np.abs(theta) / 2.0)
    newell = np.power(np.clip(v, 0.0, None), 4.0 / 3.0) * np.power(np.clip(bt, 0.0, None), 2.0 / 3.0)
    newell = newell * np.power(np.clip(sin_half, 0.0, 1.0), 8.0 / 3.0)

    new_cols = pd.DataFrame(
        {
            "bz_south_nT": np.maximum(0.0, -bz).astype("float32"),
            "ey_mV_m": (-1.0 * v * bz * 1e-3).astype("float32"),
            "log1p_flow_pressure_nPa": np.log1p(np.clip(p, a_min=0.0, a_max=None)).astype("float32"),
            "newell_phi": pd.Series(newell, index=df.index, dtype="float32"),
        },
        index=df.index,
    )
    return pd.concat([df, new_cols], axis=1)


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    lag_cols = [c for c in LAG_BASE_COLS if c in df.columns]
    if not lag_cols:
        return df

    g = df.groupby("station", sort=False)
    new_cols: dict[str, pd.Series] = {}

    for col in lag_cols:
        base = pd.to_numeric(df[col], errors="coerce")
        for lag in LAG_MINUTES:
            new_cols[f"{col}_lag{lag}m"] = g[col].shift(lag).astype("float32")

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    roll_cols = [c for c in ROLL_BASE_COLS if c in df.columns]
    if not roll_cols:
        return df

    new_cols: dict[str, pd.Series] = {}

    for col in roll_cols:
        s = pd.to_numeric(df[col], errors="coerce").astype("float32")
        past = s.groupby(df["station"], sort=False).shift(1)

        for window in ROLL_WINDOWS:
            roll = (
                past.groupby(df["station"], sort=False)
                .rolling(window=window, min_periods=1)
            )

            new_cols[f"{col}_rollmean_{window}m"] = roll.mean().reset_index(level=0, drop=True).astype("float32")
            new_cols[f"{col}_rollstd_{window}m"] = roll.std().reset_index(level=0, drop=True).astype("float32")
            new_cols[f"{col}_rollmin_{window}m"] = roll.min().reset_index(level=0, drop=True).astype("float32")
            new_cols[f"{col}_rollmax_{window}m"] = roll.max().reset_index(level=0, drop=True).astype("float32")

            abs_roll = (
                past.abs()
                .groupby(df["station"], sort=False)
                .rolling(window=window, min_periods=1)
            )
            new_cols[f"{col}_rollabsmax_{window}m"] = (
                abs_roll.max().reset_index(level=0, drop=True).astype("float32")
            )

    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out.copy()


def add_freshness_aliases(df: pd.DataFrame) -> pd.DataFrame:
    new_cols: dict[str, pd.Series] = {}
    for src, dst in FRESHNESS_ALIAS_MAP.items():
        if src in df.columns and dst not in df.columns:
            new_cols[dst] = pd.to_numeric(df[src], errors="coerce").astype("float32")

    if not new_cols:
        return df
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def add_targets(df: pd.DataFrame, event_threshold: float) -> pd.DataFrame:
    if "gic_proxy" not in df.columns:
        raise ValueError("Expected gic_proxy column in fused data for label generation.")

    g = df.groupby("station", sort=False)
    y_reg = g["gic_proxy"].shift(-FORECAST_HORIZON_MIN)
    actual_target_time = g["timestamp"].shift(-FORECAST_HORIZON_MIN)
    target_time = df["timestamp"] + pd.Timedelta(minutes=FORECAST_HORIZON_MIN)

    valid_horizon = actual_target_time.eq(target_time)
    y_reg = y_reg.where(valid_horizon, np.nan)

    new_cols = pd.DataFrame(
        {
            "y_gic_proxy_t_plus_60": pd.to_numeric(y_reg, errors="coerce").astype("float32"),
            "target_time": target_time,
            "y_event_t_plus_60": (y_reg >= event_threshold).astype("boolean"),
            "forecast_horizon_min": pd.Series(FORECAST_HORIZON_MIN, index=df.index, dtype="int16"),
        },
        index=df.index,
    )
    return pd.concat([df, new_cols], axis=1)


def write_monthly(df: pd.DataFrame, output_root: Path, force: bool) -> int:
    out = df.copy()
    out["yyyymm"] = out["timestamp"].dt.strftime("%Y%m")

    written = 0
    for yyyymm, g in out.groupby("yyyymm", sort=True):
        year = yyyymm[:4]
        out_dir = output_root / year
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"features_{yyyymm}.parquet"

        if out_path.exists() and not force:
            print(f"skip (exists): {out_path}")
            continue

        g = g.sort_values(["station", "timestamp"]).reset_index(drop=True)
        g.to_parquet(out_path, index=False)
        print(f"wrote {out_path} rows={len(g)}")
        written += 1

    return written


def main() -> None:
    args = parse_args()
    files = discover_files(args.input_root, args.months)
    df = load_fused(files, args.start_date, args.end_date)

    df = add_time_features(df)
    df = add_physics_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_freshness_aliases(df)
    df = add_targets(df, args.event_threshold)

    if args.drop_missing_target:
        df = df[df["y_gic_proxy_t_plus_60"].notna()].copy()

    df = df.sort_values(["station", "timestamp"]).reset_index(drop=True)
    written = write_monthly(df, args.output_root, args.force)
    print(f"\nDone. Wrote {written} feature monthly files.")


if __name__ == "__main__":
    main()

"""


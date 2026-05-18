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
    df["ut_hour_sin"] = np.sin(2.0 * np.pi * ut_hour / 24.0).astype("float32")
    df["ut_hour_cos"] = np.cos(2.0 * np.pi * ut_hour / 24.0).astype("float32")

    doy = ts.dt.dayofyear.astype(float)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 366.0).astype("float32")
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 366.0).astype("float32")

    if "mlt_hour" in df.columns:
        mlt = pd.to_numeric(df["mlt_hour"], errors="coerce")
        df["mlt_sin"] = np.sin(2.0 * np.pi * mlt / 24.0).astype("float32")
        df["mlt_cos"] = np.cos(2.0 * np.pi * mlt / 24.0).astype("float32")
    else:
        df["mlt_sin"] = np.nan
        df["mlt_cos"] = np.nan
    return df


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    bz = pd.to_numeric(df.get("bz_gsm_nT"), errors="coerce")
    by = pd.to_numeric(df.get("by_gsm_nT"), errors="coerce")
    bt = pd.to_numeric(df.get("bt_nT"), errors="coerce")
    v = pd.to_numeric(df.get("speed_km_s"), errors="coerce")
    p = pd.to_numeric(df.get("flow_pressure_nPa"), errors="coerce")

    df["bz_south_nT"] = np.maximum(0.0, -bz).astype("float32")
    df["ey_mV_m"] = (-1.0 * v * bz * 1e-3).astype("float32")
    df["log1p_flow_pressure_nPa"] = np.log1p(np.clip(p, a_min=0.0, a_max=None)).astype("float32")

    theta = np.arctan2(by, bz)
    sin_half = np.sin(np.abs(theta) / 2.0)
    newell = np.power(np.clip(v, 0.0, None), 4.0 / 3.0) * np.power(np.clip(bt, 0.0, None), 2.0 / 3.0)
    newell = newell * np.power(np.clip(sin_half, 0.0, 1.0), 8.0 / 3.0)
    df["newell_phi"] = newell.astype("float32")
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in LAG_BASE_COLS:
        if col not in df.columns:
            continue
        for lag in LAG_MINUTES:
            df[f"{col}_lag{lag}m"] = df.groupby("station")[col].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in ROLL_BASE_COLS:
        if col not in df.columns:
            continue
        grouped = df.groupby("station")[col]
        past = grouped.shift(1)
        for window in ROLL_WINDOWS:
            roll = past.groupby(df["station"]).rolling(window=window, min_periods=1)
            df[f"{col}_rollmean_{window}m"] = roll.mean().reset_index(level=0, drop=True)
            df[f"{col}_rollstd_{window}m"] = roll.std().reset_index(level=0, drop=True)
            df[f"{col}_rollmin_{window}m"] = roll.min().reset_index(level=0, drop=True)
            df[f"{col}_rollmax_{window}m"] = roll.max().reset_index(level=0, drop=True)
            df[f"{col}_rollabsmax_{window}m"] = roll.max().abs().reset_index(level=0, drop=True)
    return df


def add_freshness_aliases(df: pd.DataFrame) -> pd.DataFrame:
    alias_map = {
        "omni_freshness_min": "time_since_last_valid_omni_min",
        "goes_xrs_freshness_min": "time_since_last_valid_goes_xrs_min",
        "goes_mag_freshness_min": "time_since_last_valid_goes_mag_min",
        "swarm_freshness_min": "time_since_last_swarm_obs_min",
    }
    for src, dst in alias_map.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = pd.to_numeric(df[src], errors="coerce")
    return df


def add_targets(df: pd.DataFrame, event_threshold: float) -> pd.DataFrame:
    if "gic_proxy" not in df.columns:
        raise ValueError("Expected gic_proxy column in fused data for label generation.")
    df["y_gic_proxy_t_plus_60"] = df.groupby("station")["gic_proxy"].shift(-60)
    df["y_event_t_plus_60"] = (df["y_gic_proxy_t_plus_60"] >= event_threshold).astype("boolean")
    df["forecast_horizon_min"] = 60
    df["target_time"] = df["timestamp"] + pd.Timedelta(minutes=60)
    return df


def write_monthly(df: pd.DataFrame, output_root: Path, force: bool) -> int:
    df = df.copy()
    df["yyyymm"] = df["timestamp"].dt.strftime("%Y%m")
    written = 0
    for yyyymm, g in df.groupby("yyyymm"):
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

    # Final sort enforces deterministic station-time output.
    df = df.sort_values(["station", "timestamp"]).reset_index(drop=True)
    written = write_monthly(df, args.output_root, args.force)
    print(f"\nDone. Wrote {written} feature monthly files.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import chaosmagpy as cp


OUTPUT_BASE_COLUMNS = [
    "timestamp",
    "satellite",
    "latitude_deg_mean",
    "longitude_deg_mean",
    "radius_m_mean",
    "f_nT_mean",
    "b_north_nT_mean",
    "b_east_nT_mean",
    "b_center_nT_mean",
    "n_valid_f_1min",
    "n_valid_b_north_1min",
    "n_valid_b_east_1min",
    "n_valid_b_center_1min",
    "n_valid_1min_points",
    "flags_f_max",
    "flags_b_max",
    "source_collection",
    "n_rows_1min_total",
    "f_missing_frac_1min",
    "b_missing_frac_1min",
]

OUTPUT_CHAOS_COLUMNS = [
    "chaos_total_b_north_nT",
    "chaos_total_b_east_nT",
    "chaos_total_b_center_nT",
    "chaos_internal_b_north_nT",
    "chaos_internal_b_east_nT",
    "chaos_internal_b_center_nT",
    "chaos_external_b_north_nT",
    "chaos_external_b_east_nT",
    "chaos_external_b_center_nT",
    "residual_total_b_north_nT",
    "residual_total_b_east_nT",
    "residual_total_b_center_nT",
    "residual_internal_b_north_nT",
    "residual_internal_b_east_nT",
    "residual_internal_b_center_nT",
]


def sph_to_local_nec(br: np.ndarray, btheta: np.ndarray, bphi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_north = -btheta
    b_east = bphi
    b_center = -br
    return b_north, b_east, b_center


def ensure_rc_index(rc_index_file: Path, download_if_missing: bool) -> None:
    if rc_index_file.exists():
        return

    if not download_if_missing:
        raise FileNotFoundError(
            f"RC index file not found: {rc_index_file}. "
            f"Provide --rc-index-file or use --download-rc-if-missing."
        )

    rc_index_file.parent.mkdir(parents=True, exist_ok=True)
    cp.data_utils.save_RC_h5file(str(rc_index_file), read_from=None)


def compute_chaos_components(model, time_mjd2000, radius_km, theta_deg, phi_deg):
    br_tdep, bt_tdep, bp_tdep = model.synth_values_tdep(time_mjd2000, radius_km, theta_deg, phi_deg)
    br_static, bt_static, bp_static = model.synth_values_static(radius_km, theta_deg, phi_deg)
    br_gsm, bt_gsm, bp_gsm = model.synth_values_gsm(time_mjd2000, radius_km, theta_deg, phi_deg)
    br_sm, bt_sm, bp_sm = model.synth_values_sm(time_mjd2000, radius_km, theta_deg, phi_deg)

    br_internal = br_tdep + br_static
    bt_internal = bt_tdep + bt_static
    bp_internal = bp_tdep + bp_static

    br_external = br_gsm + br_sm
    bt_external = bt_gsm + bt_sm
    bp_external = bp_gsm + bp_sm

    br_total = br_internal + br_external
    bt_total = bt_internal + bt_external
    bp_total = bp_internal + bp_external

    return {
        "total": sph_to_local_nec(br_total, bt_total, bp_total),
        "internal": sph_to_local_nec(br_internal, bt_internal, bp_internal),
        "external": sph_to_local_nec(br_external, bt_external, bp_external),
    }


def process_file(infile: Path, model) -> pd.DataFrame:
    df = pd.read_parquet(infile).copy()
    # ChaosMagPy works on timezone-naive numpy datetime64 values.
    # Normalize to UTC first, then drop tz metadata explicitly.
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "latitude_deg_mean", "longitude_deg_mean", "radius_m_mean"])

    ts_naive_utc = df["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    time_mjd2000 = cp.data_utils.mjd2000(ts_naive_utc.to_numpy())
    radius_km = df["radius_m_mean"].to_numpy(dtype=float) / 1000.0
    theta_deg = 90.0 - df["latitude_deg_mean"].to_numpy(dtype=float)
    phi_deg = df["longitude_deg_mean"].to_numpy(dtype=float)

    comps = compute_chaos_components(model, time_mjd2000, radius_km, theta_deg, phi_deg)

    total_n, total_e, total_c = comps["total"]
    internal_n, internal_e, internal_c = comps["internal"]
    external_n, external_e, external_c = comps["external"]

    df["chaos_total_b_north_nT"] = total_n
    df["chaos_total_b_east_nT"] = total_e
    df["chaos_total_b_center_nT"] = total_c

    df["chaos_internal_b_north_nT"] = internal_n
    df["chaos_internal_b_east_nT"] = internal_e
    df["chaos_internal_b_center_nT"] = internal_c

    df["chaos_external_b_north_nT"] = external_n
    df["chaos_external_b_east_nT"] = external_e
    df["chaos_external_b_center_nT"] = external_c

    df["residual_total_b_north_nT"] = df["b_north_nT_mean"] - df["chaos_total_b_north_nT"]
    df["residual_total_b_east_nT"] = df["b_east_nT_mean"] - df["chaos_total_b_east_nT"]
    df["residual_total_b_center_nT"] = df["b_center_nT_mean"] - df["chaos_total_b_center_nT"]

    df["residual_internal_b_north_nT"] = df["b_north_nT_mean"] - df["chaos_internal_b_north_nT"]
    df["residual_internal_b_east_nT"] = df["b_east_nT_mean"] - df["chaos_internal_b_east_nT"]
    df["residual_internal_b_center_nT"] = df["b_center_nT_mean"] - df["chaos_internal_b_center_nT"]

    keep_cols = OUTPUT_BASE_COLUMNS + OUTPUT_CHAOS_COLUMNS
    return df[keep_cols].sort_values("timestamp").reset_index(drop=True)


def output_path(infile: Path, output_dir: Path) -> Path:
    sat = infile.parent.parent.name
    year = infile.parent.name
    out_dir = output_dir / sat / year
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = infile.name.replace("_1min.parquet", "_1min_chaos.parquet")
    return out_dir / out_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute CHAOS model and residual components for 1-minute Swarm parquet files.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/preprocessed/swarm_1min"),
        help="Directory containing 1-minute pre-CHAOS Swarm parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/preprocessed/swarm_chaos"),
        help="Directory for CHAOS-enhanced Swarm parquet files",
    )
    parser.add_argument(
        "--chaos-mat-file",
        type=Path,
        default=Path("models/chaos/CHAOS-8.5.mat"),
        help="Path to CHAOS model .mat file",
    )
    parser.add_argument(
        "--rc-index-file",
        type=Path,
        default=Path("models/chaos/RC_index.h5"),
        help="Path to RC index HDF5 file used by ChaosMagPy",
    )
    parser.add_argument(
        "--download-rc-if-missing",
        action="store_true",
        help="Download the latest RC index if the file does not exist.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    args = parser.parse_args()

    files = sorted(args.input_dir.rglob("swarm_*_1min.parquet"))
    if not files:
        raise FileNotFoundError(f"No 1-minute Swarm parquet files found under {args.input_dir}")

    ensure_rc_index(args.rc_index_file, args.download_rc_if_missing)
    cp.basicConfig["file.RC_index"] = str(args.rc_index_file)

    model = cp.load_CHAOS_matfile(str(args.chaos_mat_file))

    for infile in files:
        try:
            outfile = output_path(infile, args.output_dir)
            if outfile.exists() and not args.force:
                print(f"skip existing {outfile}")
                continue

            out = process_file(infile, model)
            out.to_parquet(outfile, index=False)
            print(f"wrote {outfile} rows={len(out)}")
        except Exception as e:
            print(f"failed {infile} error={e}")


if __name__ == "__main__":
    main()

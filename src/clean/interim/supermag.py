from __future__ import annotations

from pathlib import Path
import argparse
import ast
import re
import pandas as pd


FILENAME_RE = re.compile(r"supermag_([A-Z0-9]{3})_(\d{8})\.parquet$")


COLUMN_ORDER = [
    "timestamp",
    "station",
    "ext_sec",
    "glon_deg",
    "glat_deg",
    "mlt_hour",
    "mcolat_deg",
    "decl_deg",
    "sza_deg",
    "dbn_nez_nt",
    "dbe_nez_nt",
    "dbz_nez_nt",
    "dbn_geo_nt",
    "dbe_geo_nt",
    "dbz_geo_nt",
    "source_station",
    "source_url",
    "source_file",
]


def parse_nested_value(value, key: str):
    if isinstance(value, dict):
        return value.get(key)

    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, dict):
                return parsed.get(key)
        except Exception:
            return None

    return None


def flatten_component(df: pd.DataFrame, column: str, key: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series([None] * len(df), index=df.index)

    return df[column].map(lambda x: parse_nested_value(x, key))


def clean_one_file(infile: Path) -> pd.DataFrame:
    df = pd.read_parquet(infile).copy()
    if df.empty and len(df.columns) == 0:
        return pd.DataFrame(columns=COLUMN_ORDER)

    if "tval" in df.columns:
        df["timestamp"] = pd.to_datetime(df["tval"], unit="s", utc=True, errors="coerce")
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    elif "Timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
    elif "time" in df.columns:
        df["timestamp"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    else:
        raise ValueError(f"missing tval/timestamp column in {infile}")

    df = df.dropna(subset=["timestamp"])

    if "iaga" in df.columns:
        df["station"] = df["iaga"].astype(str)
    elif "source_station" in df.columns:
        df["station"] = df["source_station"].astype(str)
    else:
        raise ValueError(f"missing station column in {infile}")

    df["ext_sec"] = df["ext"] if "ext" in df.columns else pd.NA

    df["glon_deg"] = df["glon"] if "glon" in df.columns else pd.NA
    df["glat_deg"] = df["glat"] if "glat" in df.columns else pd.NA
    df["mlt_hour"] = df["mlt"] if "mlt" in df.columns else pd.NA
    df["mcolat_deg"] = df["mcolat"] if "mcolat" in df.columns else pd.NA
    df["decl_deg"] = df["decl"] if "decl" in df.columns else pd.NA
    df["sza_deg"] = df["sza"] if "sza" in df.columns else pd.NA

    df["dbn_nez_nt"] = flatten_component(df, "N", "nez")
    df["dbe_nez_nt"] = flatten_component(df, "E", "nez")
    df["dbz_nez_nt"] = flatten_component(df, "Z", "nez")

    df["dbn_geo_nt"] = flatten_component(df, "N", "geo")
    df["dbe_geo_nt"] = flatten_component(df, "E", "geo")
    df["dbz_geo_nt"] = flatten_component(df, "Z", "geo")

    if "source_station" not in df.columns:
        df["source_station"] = df["station"]

    if "source_url" not in df.columns:
        df["source_url"] = pd.NA

    df["source_file"] = str(infile)

    df = df.sort_values("timestamp")
    df = df.drop_duplicates(subset=["station", "timestamp"], keep="first")

    return df[COLUMN_ORDER].reset_index(drop=True)


def parse_file_info(infile: Path) -> tuple[str, str, str]:
    m = FILENAME_RE.match(infile.name)
    if not m:
        raise ValueError(f"unexpected filename format: {infile.name}")

    station = m.group(1)
    yyyymmdd = m.group(2)
    year = yyyymmdd[:4]
    month = yyyymmdd[4:6]

    return station, year, month


def daily_output_path(infile: Path, input_dir: Path, output_dir: Path) -> Path:
    rel = infile.relative_to(input_dir)
    return output_dir / rel


def monthly_output_path(output_dir: Path, station: str, year: str, month: str) -> Path:
    out_dir = output_dir / station / year
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"supermag_{station}_{year}{month}.parquet"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean raw SuperMAG parquet files into interim daily or monthly parquet files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/raw/supermag"),
        help="Root directory containing raw daily SuperMAG parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/interim/supermag"),
        help="Root directory for cleaned interim SuperMAG parquet files.",
    )
    parser.add_argument(
        "--clean-type",
        default="monthly",
        choices=["monthly", "daily"],
        help="Output cleaned daily files or monthly concatenated files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="If set, overwrite existing cleaned output files.",
    )
    args = parser.parse_args()

    files = sorted(args.input_dir.rglob("supermag_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {args.input_dir}")

    if args.clean_type == "daily":
        for infile in files:
            try:
                outfile = daily_output_path(infile, args.input_dir, args.output_dir)

                if outfile.exists() and not args.force:
                    print(f"skip existing {outfile}")
                    continue

                df = clean_one_file(infile)
                outfile.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(outfile, index=False)

                print(f"cleaned daily {infile} -> {outfile} rows={len(df)}")

            except Exception as e:
                print(f"failed {infile} error={e}")

    elif args.clean_type == "monthly":
        grouped: dict[tuple[str, str, str], list[Path]] = {}

        for infile in files:
            try:
                station, year, month = parse_file_info(infile)
                grouped.setdefault((station, year, month), []).append(infile)
            except Exception as e:
                print(f"failed {infile} error={e}")

        for (station, year, month), month_files in grouped.items():
            try:
                outfile = monthly_output_path(args.output_dir, station, year, month)

                if outfile.exists() and not args.force:
                    print(f"skip existing {outfile}")
                    continue

                dfs: list[pd.DataFrame] = []
                for path in sorted(month_files):
                    try:
                        cleaned = clean_one_file(path)
                        if not cleaned.empty:
                            dfs.append(cleaned)
                    except Exception as file_error:
                        print(f"failed file {path} error={file_error}")

                if not dfs:
                    print(f"skip monthly station={station} year={year} month={month} (no valid daily files)")
                    continue

                out = pd.concat(dfs, ignore_index=True)

                out = out.sort_values("timestamp")
                out = out.drop_duplicates(subset=["station", "timestamp"], keep="first")
                out = out[COLUMN_ORDER].reset_index(drop=True)

                outfile.parent.mkdir(parents=True, exist_ok=True)
                out.to_parquet(outfile, index=False)

                print(f"wrote monthly {outfile} rows={len(out)}")

            except Exception as e:
                print(
                    f"failed monthly station={station} year={year} month={month} error={e}"
                )


if __name__ == "__main__":
    main()

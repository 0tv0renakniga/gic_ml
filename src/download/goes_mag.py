#!/usr/bin/env python3
from __future__ import annotations

import argparse
import calendar
import os
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

# note: this assumes you are running the script from parent dir of src
sys.path.append(os.getcwd())

from src.download.goes_config import GOES_SOURCES

DAILY_RE = re.compile(r"d(\d{8})")


def iter_months(start_date: date, end_date: date):
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        yield y, m
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1


def fetch_nc_names(url: str) -> list[str]:
    result = subprocess.run(
        ["curl", "-fsSL", url],
        check=True,
        capture_output=True,
        text=True,
    )
    html = result.stdout
    return sorted(set(re.findall(r'href="([^"]+\.nc)"', html)))


def in_range(filename: str, start_date: date, end_date: date) -> bool:
    m = DAILY_RE.search(filename)
    if not m:
        return False
    d = m.group(1)
    day = date.fromisoformat(f"{d[:4]}-{d[4:6]}-{d[6:8]}")
    return start_date <= day <= end_date


def download(url: str, outdir: Path, force: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / url.rsplit("/", 1)[-1]

    if outfile.exists() and not force:
        print(f"skip existing {outfile}")
        return

    subprocess.run(["curl", "-fL", url, "-o", str(outfile)], check=True)
    print(f"downloaded {url} -> {outfile}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download GOES MAG .nc files for a date range."
    )
    parser.add_argument(
        "--satellites", nargs="+", default=["goes15", "goes16", "goes17", "goes18"]
    )
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/goes_mag"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)

    for sat in args.satellites:
        if sat not in GOES_SOURCES or "mag" not in GOES_SOURCES[sat]:
            print(f"skip {sat}: no mag config")
            continue

        base_url = GOES_SOURCES[sat]["mag"]["base_url"]

        try:
            for year, month in iter_months(start_date, end_date):
                month_url = f"{base_url.rstrip('/')}/{year:04d}/{month:02d}/"
                try:
                    names = fetch_nc_names(month_url)
                except subprocess.CalledProcessError:
                    continue

                matched = [
                    name for name in names if in_range(name, start_date, end_date)
                ]
                for name in matched:
                    url = month_url + name
                    # Update outdir to include sat, year, and month subdirectories
                    sat_outdir = args.output_dir / sat / f"{year:04d}" / f"{month:02d}"
                    download(url, sat_outdir, args.force)

        except Exception as e:
            print(f"failed satellite={sat} error={e}")


if __name__ == "__main__":
    main()

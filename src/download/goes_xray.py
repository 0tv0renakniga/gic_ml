#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import re
import subprocess
from datetime import date
import sys
import os
# note: this assumes you are running the script from parent dir of src
sys.path.append(os.getcwd())

from src.download.goes_config import GOES_SOURCES


MISSION_SPAN_RE = re.compile(r"_s(\d{8})_e(\d{8})_")
YEARLY_RE = re.compile(r"_y(\d{4})_")


def fetch_nc_names(url: str) -> list[str]:
    result = subprocess.run(
        ["curl", "-fsSL", url],
        check=True,
        capture_output=True,
        text=True,
    )
    html = result.stdout
    return sorted(set(re.findall(r'href="([^"]+\.nc)"', html)))


def intersects_file_range(filename: str, start_date: date, end_date: date) -> bool:
    m = MISSION_SPAN_RE.search(filename)
    if m:
        s = date.fromisoformat(f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:8]}")
        e = date.fromisoformat(f"{m.group(2)[:4]}-{m.group(2)[4:6]}-{m.group(2)[6:8]}")
        return not (e < start_date or s > end_date)

    m = YEARLY_RE.search(filename)
    if m:
        year = int(m.group(1))
        return start_date.year <= year <= end_date.year

    return False


def download(url: str, outdir: Path, force: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / url.rsplit("/", 1)[-1]

    if outfile.exists() and not force:
        print(f"skip existing {outfile}")
        return

    subprocess.run(["curl", "-fL", url, "-o", str(outfile)], check=True)
    print(f"downloaded {url} -> {outfile}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GOES XRS .nc files for a date range.")
    parser.add_argument("--satellites", nargs="+", default=["goes15", "goes16", "goes17", "goes18"])
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/goes/xray"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)

    for sat in args.satellites:
        if sat not in GOES_SOURCES or "xray" not in GOES_SOURCES[sat]:
            print(f"skip {sat}: no xray config")
            continue

        base_url = GOES_SOURCES[sat]["xray"]["base_url"]

        try:
            names = fetch_nc_names(base_url)
            matched = [name for name in names if intersects_file_range(name, start_date, end_date)]

            if not matched:
                print(f"no xray matches for {sat}")
                continue

            for name in matched:
                url = base_url.rstrip("/") + "/" + name
                download(url, args.output_dir / sat, args.force)

        except Exception as e:
            print(f"failed satellite={sat} error={e}")


if __name__ == "__main__":
    main()

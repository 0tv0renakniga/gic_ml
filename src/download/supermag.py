#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd


BASE_URL = "https://supermag.jhuapl.edu/services/data-api.php"
DEFAULT_STATIONS = ["YKC", "MEA", "SOD", "ABK"]

REQUEST_TIMEOUT_SECONDS = 120
REQUEST_SLEEP_SECONDS = 2.0

N_RETRIES = 1
RETRY_BACKOFF_SECONDS = 10.0


def date_range(start_date: str | pd.Timestamp, end_date: str | pd.Timestamp) -> list[pd.Timestamp]:
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if end < start:
        raise ValueError(f"end date {end:%Y-%m-%d} is before start date {start:%Y-%m-%d}")

    return list(pd.date_range(start, end, freq="D"))


def month_chunks(start_date: str, end_date: str):
    """
    Yield monthly chunks between start_date and end_date.

    Example:
        2014-01-15 to 2014-03-10 yields:
            2014-01-15 to 2014-01-31
            2014-02-01 to 2014-02-28
            2014-03-01 to 2014-03-10
    """
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if end < start:
        raise ValueError(f"end date {end:%Y-%m-%d} is before start date {start:%Y-%m-%d}")

    current = start.replace(day=1)

    while current <= end:
        month_start = current
        month_end = current + pd.offsets.MonthEnd(0)

        chunk_start = max(start, month_start)
        chunk_end = min(end, month_end)

        yield chunk_start, chunk_end

        current = current + pd.offsets.MonthBegin(1)


def flags_to_query(flags: str) -> str:
    parts = []

    for flag in flags.split(","):
        flag = flag.strip().lower()
        if not flag:
            continue

        if flag == "all":
            parts.extend(["mlt", "mag", "geo", "decl", "sza"])
        elif flag == "baseline=all":
            continue
        else:
            parts.append(flag)

    return "".join(f"&{part}" for part in parts)


def build_url(userid: str, station: str, day: pd.Timestamp, flags: str) -> str:
    start = urllib.parse.quote(day.strftime("%Y-%m-%dT00:00"), safe="")
    logon = urllib.parse.quote(userid, safe="")
    station = urllib.parse.quote(station.upper(), safe="")

    return (
        f"{BASE_URL}?python&nohead"
        f"&start={start}"
        f"&logon={logon}"
        f"&extent={86400:012d}"
        f"{flags_to_query(flags)}"
        f"&station={station}"
    )


def fetch_day(userid: str, station: str, day: pd.Timestamp, flags: str) -> pd.DataFrame:
    url = build_url(userid, station, day, flags)

    with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        text = response.read().decode("utf-8").strip()

    if not text or text == "OK":
        return pd.DataFrame()

    if text.startswith("ERROR"):
        raise RuntimeError(text)

    data = json.loads(text)
    df = pd.DataFrame(data)

    df["source_station"] = station.upper()
    df["source_url"] = url

    return df


def fetch_day_with_retries(
    userid: str,
    station: str,
    day: pd.Timestamp,
    flags: str,
) -> pd.DataFrame:
    """
    Fetch one station/day with retry handling.

    N_RETRIES means retries after the initial attempt.
    So N_RETRIES = 3 gives up to 4 total attempts.
    """
    total_attempts = N_RETRIES + 1
    last_error: Exception | None = None

    for attempt in range(1, total_attempts + 1):
        try:
            return fetch_day(userid, station, day, flags)

        except RuntimeError:
            # SuperMAG returned an explicit ERROR.
            # Usually this will not be fixed by retrying.
            raise

        except urllib.error.HTTPError as e:
            last_error = e

            # Retry only common temporary/server-side HTTP errors.
            if e.code not in {429, 500, 502, 503, 504}:
                raise

        except (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            ConnectionResetError,
            json.JSONDecodeError,
            OSError,
        ) as e:
            last_error = e

        if attempt >= total_attempts:
            break

        wait = RETRY_BACKOFF_SECONDS * attempt
        print(
            f"retry station={station.upper()} day={day:%Y-%m-%d} "
            f"attempt={attempt}/{total_attempts} wait={wait:.1f}s error={last_error}"
        )
        time.sleep(wait)

    raise RuntimeError(
        f"failed after {total_attempts} attempts "
        f"station={station.upper()} day={day:%Y-%m-%d} error={last_error}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download daily SuperMAG station data.")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--stations", nargs="+", default=DEFAULT_STATIONS)
    parser.add_argument("--userid", default=os.environ.get("SUPERMAG_USERID"))
    parser.add_argument("--flags", default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/supermag"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.userid:
        raise ValueError("missing --userid or SUPERMAG_USERID environment variable")

    failures = []

    for chunk_start, chunk_end in month_chunks(args.start_date, args.end_date):
        print(f"\nstarting chunk {chunk_start:%Y-%m-%d} to {chunk_end:%Y-%m-%d}")

        for station in args.stations:
            station = station.upper()

            for day in date_range(chunk_start, chunk_end):
                out_dir = args.output_dir / station / f"{day:%Y}" / f"{day:%m}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / f"supermag_{station}_{day:%Y%m%d}.parquet"

                if out_file.exists() and not args.force:
                    print(f"skip existing {out_file}")
                    continue

                try:
                    df = fetch_day_with_retries(args.userid, station, day, args.flags)
                    df.to_parquet(out_file, index=False)
                    print(f"saved {out_file} rows={len(df)}")

                except Exception as e:
                    print(f"failed station={station} day={day:%Y-%m-%d} error={e}")
                    failures.append((station, day.strftime("%Y-%m-%d"), str(e)))

                time.sleep(REQUEST_SLEEP_SECONDS)

    if failures:
        print("\ncompleted with failures:")
        for station, day, error in failures:
            print(f"  station={station} day={day} error={error}")
    else:
        print("\ncompleted with no failures")


if __name__ == "__main__":
    main()
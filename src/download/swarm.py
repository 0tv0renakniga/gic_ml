#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
from viresclient import SwarmRequest


COLLECTIONS = {
    "A": "SW_OPER_MAGA_LR_1B",
    "B": "SW_OPER_MAGB_LR_1B",
    "C": "SW_OPER_MAGC_LR_1B",
}


MEASUREMENTS = ["F", "B_NEC", "Flags_F", "Flags_B"]
AUXILIARIES = ["Latitude", "Longitude", "Radius", "Spacecraft"]


def date_range(start_date: str, end_date: str) -> list[pd.Timestamp]:
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    return list(pd.date_range(start, end, freq="D"))


def fetch_day(sat: str, day: pd.Timestamp) -> pd.DataFrame:
    request = SwarmRequest()
    request.set_collection(COLLECTIONS[sat])
    request.set_products(
        measurements=MEASUREMENTS,
        auxiliaries=AUXILIARIES,
    )

    start_time = day.strftime("%Y-%m-%dT00:00:00Z")
    end_time = (day + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")

    data = request.get_between(
        start_time=start_time,
        end_time=end_time,
        asynchronous=False,
    )

    df = data.as_dataframe().reset_index()

    if "B_NEC" in df.columns:
        b = pd.DataFrame(df["B_NEC"].tolist(), columns=["B_N", "B_E", "B_C"])
        df = pd.concat([df.drop(columns=["B_NEC"]), b], axis=1)

    df["source_collection"] = COLLECTIONS[sat]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download daily Swarm MAGx_LR_1B parquet files from VirES.")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--satellites", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/swarm"))
    args = parser.parse_args()

    for sat in args.satellites:
        for day in date_range(args.start_date, args.end_date):
            out_dir = args.output_dir / sat / f"{day:%Y}" / f"{day:%m}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"swarm_{sat}_{day:%Y%m%d}.parquet"

            if out_file.exists():
                continue

            try:
                df = fetch_day(sat, day)
                df.to_parquet(out_file, index=False)
                print(f"saved {out_file} rows={len(df)}")
            except Exception as e:
                print(f"failed sat={sat} day={day:%Y-%m-%d} error={e}")


if __name__ == "__main__":
    main()

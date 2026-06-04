## 1. `src/clean/interim`

### 1.1 `src/clean/interim/goes_mag.py`
usage: goes_mag.py [-h] [--raw-dir RAW_DIR] [--output-dir OUTPUT_DIR]
                   [--satellites [SATELLITES ...]] [--start-date START_DATE] [--end-date END_DATE]

Clean raw GOES MAG NetCDF files into standardized interim monthly parquet files.

options:
  -h, --help            show this help message and exit
  --raw-dir RAW_DIR     Root directory containing raw GOES MAG .nc files.
  --output-dir OUTPUT_DIR
                        Root directory for cleaned interim parquet output.
  --satellites [SATELLITES ...]
                        Optional filters like goes15 goes16 goes17 goes18
  --start-date START_DATE
                        Optional inclusive start date YYYY-MM-DD
  --end-date END_DATE   Optional inclusive end date YYYY-MM-DD

---

### 1.2 `src/clean/interim/omni.py`
usage: omni.py [-h] [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR]

Convert yearly OMNI .lst files into monthly parquet files.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Directory containing omni_min_YYYY.lst files
  --output-dir OUTPUT_DIR
                        Directory to write monthly parquet files

---

### 1.3 `src/clean/interim/swarm.py`
usage: swarm.py [-h] [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR]
                [--clean-type {monthly,daily}] [--force]

Clean raw Swarm parquet files into interim daily or monthly parquet files.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Root directory containing raw daily Swarm parquet files
  --output-dir OUTPUT_DIR
                        Root directory for cleaned interim Swarm parquet files
  --clean-type {monthly,daily}
                        Output cleaned daily files or monthly concatenated files
  --force               If set, overwrite existing cleaned daily/monthly output files.

---

### 1.4 `src/clean/interim/supermag.py`
usage: supermag.py [-h] [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR]
                   [--clean-type {monthly,daily}] [--force]

Clean raw SuperMAG parquet files into interim daily or monthly parquet files.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Root directory containing raw daily SuperMAG parquet files.
  --output-dir OUTPUT_DIR
                        Root directory for cleaned interim SuperMAG parquet files.
  --clean-type {monthly,daily}
                        Output cleaned daily files or monthly concatenated files.
  --force               If set, overwrite existing cleaned output files.

---

### 1.5 `src/clean/interim/goes_xrs.py`
usage: goes_xrs.py [-h] [--raw-dir RAW_DIR] [--output-dir OUTPUT_DIR]
                   [--satellites [SATELLITES ...]] [--start-date START_DATE] [--end-date END_DATE]

Clean raw GOES XRS NetCDF files into interim monthly parquet files.

options:
  -h, --help            show this help message and exit
  --raw-dir RAW_DIR     Root directory containing raw GOES XRS .nc files.
  --output-dir OUTPUT_DIR
                        Root directory for cleaned interim parquet output.
  --satellites [SATELLITES ...]
                        Optional satellite filters like goes15 goes16 goes17 goes18
  --start-date START_DATE
                        Optional inclusive start date YYYY-MM-DD
  --end-date END_DATE   Optional inclusive end date YYYY-MM-DD

---

## 2. src/preprocess`

### 2.1 src/preprocess/goes_mag.py
usage: goes_mag.py [-h] [--input-root INPUT_ROOT] [--output-root OUTPUT_ROOT]
                   [--satellites [SATELLITES ...]]

Preprocess interim GOES MAG parquet files.

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
  --output-root OUTPUT_ROOT
  --satellites [SATELLITES ...]
                        Optional sat filters like goes15 goes16

---

### 2.2 src/preprocess/omni.py
usage: omni.py [-h] [--input-root INPUT_ROOT] [--output-root OUTPUT_ROOT] [--start-date START_DATE]
               [--end-date END_DATE] [--force]

Preprocess interim OMNI parquet files into standardized monthly source tables.

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
                        Root directory containing interim OMNI parquet files.
  --output-root OUTPUT_ROOT
                        Root directory for preprocessed OMNI parquet output.
  --start-date START_DATE
                        Optional inclusive start date YYYY-MM-DD.
  --end-date END_DATE   Optional inclusive end date YYYY-MM-DD.
  --force               Overwrite existing output files.

---

### 2.3 src/preprocess/supermag.py
usage: supermag.py [-h] [--input-root INPUT_ROOT] [--output-root OUTPUT_ROOT]
                   [--stations [STATIONS ...]] [--reindex-minutely | --no-reindex-minutely]
                   [--start-date START_DATE] [--end-date END_DATE] [--force]

Preprocess interim SuperMAG parquet files.

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
  --output-root OUTPUT_ROOT
  --stations [STATIONS ...]
                        Optional station filters like YKC MEA SOD ABK
  --reindex-minutely, --no-reindex-minutely
                        Reindex each station-month to 1-minute cadence over observed bounds.
  --start-date START_DATE
                        Optional inclusive start date YYYY-MM-DD
  --end-date END_DATE   Optional inclusive end date YYYY-MM-DD
  --force               Overwrite existing outputs.

---

### 2.4 src/preprocess/goes_xrs.py
usage: goes_xrs.py [-h] [--input-root INPUT_ROOT] [--output-root OUTPUT_ROOT]
                   [--satellites [SATELLITES ...]]

Preprocess interim GOES XRS parquet files.

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
  --output-root OUTPUT_ROOT
  --satellites [SATELLITES ...]
                        Optional sat filters like goes15 goes16

---

### 2.5 src/preprocess/swarm_1min.py
usage: swarm_1min.py [-h] [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR] [--force]

Aggregate monthly Swarm interim parquet files to vectorized 1-minute cadence.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Directory containing monthly cleaned Swarm parquet files
  --output-dir OUTPUT_DIR
                        Directory for 1-minute pre-CHAOS Swarm parquet files
  --force               Overwrite existing output files.

---

### 2.6 src/preprocess/swarm_chaos.py
* note: must be run after  src/preprocess/swarm_1min.py since chaos uses the output of the 1min script

usage: swarm_chaos.py [-h] [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR]
                      [--chaos-mat-file CHAOS_MAT_FILE] [--rc-index-file RC_INDEX_FILE]
                      [--download-rc-if-missing] [--force]

Compute CHAOS model and residual components for 1-minute Swarm parquet files.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Directory containing 1-minute pre-CHAOS Swarm parquet files
  --output-dir OUTPUT_DIR
                        Directory for CHAOS-enhanced Swarm parquet files
  --chaos-mat-file CHAOS_MAT_FILE
                        Path to CHAOS model .mat file
  --rc-index-file RC_INDEX_FILE
                        Path to RC index HDF5 file used by ChaosMagPy
  --download-rc-if-missing
                        Download the latest RC index if the file does not exist.
  --force               Overwrite existing output files.

---

## 3. `src/fusion`

### 3.1 src/fusion/data_fusion.py
usage: data_fusion.py [-h] [--supermag-root SUPERMAG_ROOT] [--omni-root OMNI_ROOT]
                      [--goes-xrs-root GOES_XRS_ROOT] [--goes-mag-root GOES_MAG_ROOT]
                      [--swarm-root SWARM_ROOT] [--output-root OUTPUT_ROOT] [--months [MONTHS ...]]
                      [--start-date START_DATE] [--end-date END_DATE]
                      [--source-lookback-min SOURCE_LOOKBACK_MIN]
                      [--swarm-lookback-min SWARM_LOOKBACK_MIN] [--force]

Build leakage-safe station-time fusion tables using SuperMAG as base and backward/as-of joins for
OMNI, GOES, and Swarm.

options:
  -h, --help            show this help message and exit
  --supermag-root SUPERMAG_ROOT
  --omni-root OMNI_ROOT
  --goes-xrs-root GOES_XRS_ROOT
  --goes-mag-root GOES_MAG_ROOT
  --swarm-root SWARM_ROOT
  --output-root OUTPUT_ROOT
  --months [MONTHS ...]
                        Optional YYYYMM filters. If omitted, process all available SuperMAG months.
  --start-date START_DATE
                        Optional inclusive start date YYYY-MM-DD
  --end-date END_DATE   Optional inclusive end date YYYY-MM-DD
  --source-lookback-min SOURCE_LOOKBACK_MIN
                        Max backward lookback (minutes) for OMNI and GOES as-of joins.
  --swarm-lookback-min SWARM_LOOKBACK_MIN
                        Max backward lookback (minutes) for Swarm as-of joins.
  --force               Overwrite existing fused monthly outputs.

---

## 4. `src/clean/fused`

### 4.1 src/clean/fused/clean_fused_station_times.py
usage: clean_fused_station_times.py [-h] [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR]
                                    [--lookahead-min LOOKAHEAD_MIN] [--force]

Clean fused station-time monthly parquets by enforcing a canonical source-prefixed schema, time-safe
station/timestamp indexing, bounded month-edge continuity handling, and downstream-ready column
cleanup.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Root of fused station_time_master parquets (YYYY/ subdirs).
  --output-dir OUTPUT_DIR
                        Root for cleaned fused output parquets (YYYY/ subdirs created).
  --lookahead-min LOOKAHEAD_MIN
                        Bounded next-month lookahead in minutes for month-edge continuity checks.
  --force               Overwrite existing output parquet files.

---

## 5. `src/target`

### 5.1 src/targets/build_station_thresholds.py
usage: build_station_thresholds.py [-h] [--input-dir INPUT_DIR] [--output-csv OUTPUT_CSV]
                                   [--train-start-year TRAIN_START_YEAR]
                                   [--train-end-year TRAIN_END_YEAR] [--months [MONTHS ...]]
                                   [--force]

Build frozen station-specific p95/p99 thresholds from training-only cleaned fused station-time
parquet files using Polars.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Root of cleaned fused monthly parquet files.
  --output-csv OUTPUT_CSV
                        Output CSV path for station thresholds.
  --train-start-year TRAIN_START_YEAR
                        First training year to include.
  --train-end-year TRAIN_END_YEAR
                        Last training year to include.
  --months [MONTHS ...]
                        Optional YYYYMM filters.
  --force               Overwrite existing output CSV.

---

### 5.2 src/targets/attach_station_targets.py
* must be run after src/targets/build_station_thresholds.py

usage: attach_station_targets.py [-h] [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR]
                                 [--thresholds-csv THRESHOLDS_CSV] [--months [MONTHS ...]] [--force]

Attach frozen station-specific p95/p99 classification targets to cleaned fused monthly parquet files
using strict forward windows.

options:
  -h, --help            show this help message and exit
  --input-dir INPUT_DIR
                        Root of cleaned fused monthly parquet files.
  --output-dir OUTPUT_DIR
                        Root for labeled monthly parquet outputs.
  --thresholds-csv THRESHOLDS_CSV
                        CSV of frozen station thresholds with columns station,p95,p99.
  --months [MONTHS ...]
                        Optional YYYYMM filters.
  --force               Overwrite existing output parquet files.

---

## 6. `src/features`

### 6.1 src/features/build_feature_regimes.py
usage: build_feature_regimes.py [-h] [--input-root INPUT_ROOT] [--output-root OUTPUT_ROOT]
                                [--months [MONTHS ...]] [--force]

Build a single standardized compact feature table from labeled fused monthly parquet files.

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
                        Root of labeled fused parquet files.
  --output-root OUTPUT_ROOT
                        Root for standardized feature outputs.
  --months [MONTHS ...]
                        Optional YYYYMM filters.
  --force               Overwrite existing monthly outputs.

---

### 6.2 src/features/evaluate_feature_importance.py
* note: needs to be run after src/features/build_feature_regimes.py since it needs features to evaluate the importance

usage: evaluate_feature_importance.py [-h] [--input-root INPUT_ROOT] [--output-root OUTPUT_ROOT]
                                      [--feature-metadata-json FEATURE_METADATA_JSON]
                                      [--targets [TARGETS ...]] [--max-rows MAX_ROWS]
                                      [--random-seed RANDOM_SEED] [--top-k-global TOP_K_GLOBAL]
                                      [--top-k-per-family TOP_K_PER_FAMILY]

Evaluate feature importance for standardized classification datasets.

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
                        Root containing one directory per target with train/val/test parquet files.
  --output-root OUTPUT_ROOT
                        Directory where feature-importance reports will be written.
  --feature-metadata-json FEATURE_METADATA_JSON
                        JSON file containing canonical feature_columns list.
  --targets [TARGETS ...]
                        Optional subset of target column names to evaluate.
  --max-rows MAX_ROWS   Maximum number of train rows to sample per target for importance evaluation.
  --random-seed RANDOM_SEED
                        Random seed for reproducible sampling and model fitting.
  --top-k-global TOP_K_GLOBAL
                        Maximum number of globally recommended features.
  --top-k-per-family TOP_K_PER_FAMILY
                        Maximum number of recommended features per source family.

---

## 7. `src/dataset`

### 7.1 src/dataset/build_ml_dataset.py
usage: build_ml_dataset.py [-h] [--input-root INPUT_ROOT] [--output-root OUTPUT_ROOT]
                           [--months [MONTHS ...]] [--split-summary-csv SPLIT_SUMMARY_CSV]
                           [--split-by {year,date}] [--split-config-json SPLIT_CONFIG_JSON]
                           [--drop-missing-targets | --no-drop-missing-targets] [--force]

Build ML-ready classification datasets from standardized fused feature parquet files using Polars.

options:
  -h, --help            show this help message and exit
  --input-root INPUT_ROOT
  --output-root OUTPUT_ROOT
  --months [MONTHS ...]
                        Optional YYYYMM filters for feature files.
  --split-summary-csv SPLIT_SUMMARY_CSV
                        Optional split summary from earlier features inspection.
  --split-by {year,date}
                        Split strategy: year-based or explicit date ranges from --split-config-json.
  --split-config-json SPLIT_CONFIG_JSON
                        Optional JSON containing date ranges for train/val/test when --split-by
                        date.
  --drop-missing-targets, --no-drop-missing-targets
                        Drop rows missing a task target before writing each split.
  --force               Overwrite existing output files.

---

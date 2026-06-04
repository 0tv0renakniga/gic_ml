# Project Pipeline and Reproducibility Guide

This repository contains a modular machine learning pipeline for station-level geomagnetic disturbance forecasting using fused space weather observations from GOES XRS, GOES magnetometer, OMNI, Swarm, and SuperMAG.

Because the full historical workflow depends on external data providers, multi-year downloads, and non-redistributable SuperMAG data, the repository supports two reproducibility paths:

1. A full-data workflow for reconstructing the complete project pipeline.
2. A smoke-test workflow that validates the core pipeline on compact test data under `data/test/`.

## Environment setup

This project uses `uv` for dependency management.

1. Install `uv` by following the official guide:
   [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/)

2. From the repository root, create and sync the environment:

```bash
uv sync
```

3. Run Python modules through `uv`:

```bash
uv run python -m <module_name>
```

## External data access

The full historical workflow requires credentials for upstream data providers.

### SuperMAG

SuperMAG data cannot be redistributed with this repository. To run the full download pipeline, register for an academic account and record your username:

[https://supermag.jhuapl.edu/info/?page=faq](https://supermag.jhuapl.edu/info/?page=faq)

### NASA Earthdata

GOES and OMNI access may require Earthdata authentication through a `~/.netrc` file:

```text
machine urs.earthdata.nasa.gov
   login YOUR_USERNAME
   password YOUR_PASSWORD
```

### ESA VirES

Swarm access uses `viresclient`. Initialize your access token with:

```bash
uv run viresclient set_token
```

## Pipeline overview

The project follows an 11-stage modular pipeline:

1. `src/download/`
   - Download GOES XRS, GOES MAG, OMNI, Swarm, and SuperMAG data.

2. `src/clean/interim/`
   - Clean and standardize each source dataset.

3. `src/preprocess/`
   - Prepare cleaned source data for fusion.
   - Run `swarm_1min.py` before `swarm_chaos.py`.

4. `src/fusion/`
   - Join the preprocessed data into a unified station-time dataset.

5. `src/clean/fused/`
   - Clean the fused station-time dataset.

6. `src/targets/`
   - Build station thresholds with `build_station_thresholds.py`.
   - Attach labels with `attach_station_targets.py`.

7. `src/features/build_feature_regimes.py`
   - Add standardized and regime-based features.

8. `src/dataset/build_ml_dataset.py`
   - Build train, validation, and test splits.

9. `src/features/evaluate_feature_importance.py`
   - Evaluate source-specific feature groups.

10. `src/models/`
   - Train baselines and classifiers.

11. `src/evaluation/`
   - Evaluate model outputs and generate summary figures.

## Repository layout

```text
src/
├── clean/
├── dataset/
├── download/
├── evaluation/
├── features/
├── fusion/
├── models/
├── preprocess/
├── targets/
└── tests/

data/
├── raw/
│   ├── goes_xrs/
│   ├── goes_mag/
│   ├── omni/
│   ├── swarm/
│   └── supermag/
└── test/
    ├── raw/
    │   ├── goes_xrs/
    │   ├── goes_mag/
    │   ├── omni/
    │   ├── swarm/
    │   └── supermag/
    ├── clean/
    │   ├── interim/
    │   └── fused/
    ├── preprocess/
    ├── fusion/
    ├── targets/
    ├── features/
    ├── dataset/
    ├── models/
    └── evaluation/
```

The `data/raw/` tree is used for the full historical workflow. The `data/test/` tree is reserved for smoke-test inputs and outputs and mirrors the real pipeline layout so that all smoke-test artifacts remain isolated from production-scale data.

## Smoke test workflow

The smoke test is designed to validate the core processing path from pipeline stages 2-11 using compact test inputs under `data/test/`. It is intentionally narrow: the goal is to verify build stability, pathing, schema compatibility, and downstream artifact creation without requiring a full historical data rebuild.

### Smoke-test design rules

The smoke-test workflow follows these rules:

- `data/test/` is the single smoke-test root.
- Raw smoke-test files mirror the real source-specific directory layout.
- All sources use the same timestamp window so that fusion logic is exercised consistently.
- All derived smoke-test artifacts remain inside `data/test/`.
- The smoke test asserts the presence of key downstream outputs rather than only printing a success message.
- The smoke test validates the core workflow only and does not attempt exhaustive benchmarking.

### Smoke-test scripts

The smoke-test utilities live in `src/tests/`:

- `generate_synthetic_smoke_test_data.py`
  - Generates synthetic raw SuperMAG files for smoke-test use.

- `generate_subset_smoke_test_data.py`
  - Creates compact matching subsets for OMNI, GOES XRS, GOES MAG, and Swarm over the same test window.

- `run_smoke_test.py`
  - Runs the end-to-end smoke-test workflow using `data/test/` as the data root and verifies required downstream outputs.

### Smoke-test raw data layout

The smoke-test raw-data tree mirrors the real raw-data structure:

```text
data/test/raw/
├── goes_xrs/
├── goes_mag/
├── omni/
├── swarm/
└── supermag/
    └── {station}/
        └── {YYYY}/
            └── {MM}/
                └── supermag_{station}_{YYYYMMDD}.parquet
```

### SuperMAG smoke-test schema

Raw SuperMAG smoke-test files should match the filename pattern and column schema expected by `src/clean/interim/supermag.py`.

Expected filename format:

```text
supermag_{STATION}_{YYYYMMDD}.parquet
```

Expected raw columns:

```text
[
  "tval",
  "ext",
  "iaga",
  "glon",
  "glat",
  "mlt",
  "mcolat",
  "decl",
  "sza",
  "N",
  "E",
  "Z",
  "source_station",
  "source_url"
]
```

Notes:

- `tval` should be parseable as Unix seconds.
- `iaga` should identify the station.
- `N`, `E`, and `Z` should preserve the structure expected by the cleaner, including `geo` and `nez` values.
- `source_station` should match the station directory and station code in the filename.
- `source_url` can point to the SuperMAG service URL used by the real pipeline metadata.

### Smoke-test outputs

All smoke-test outputs should remain inside `data/test/`. Expected output directories include:

```text
data/test/clean/interim/
data/test/preprocess/
data/test/fusion/
data/test/clean/fused/
data/test/targets/
data/test/features/
data/test/dataset/
data/test/models/
data/test/evaluation/
```

Once implemented, `run_smoke_test.py` should verify the existence of a small set of required downstream artifacts before reporting success.

### Planned smoke-test execution

```bash
uv run python -m src.tests.generate_synthetic_smoke_test_data
uv run python -m src.tests.generate_subset_smoke_test_data
uv run python -m src.tests.run_smoke_test
```

[ADD FINAL EXPECTED OUTPUT FILES AND SUCCESS MESSAGE HERE AFTER IMPLEMENTATION]

## Full-data reconstruction

The full-data workflow is significantly slower than the smoke test because it reconstructs a multi-year archive from external providers.

Example SuperMAG download command:

```bash
uv run python -m src.download.supermag \
  --start-date 2015-01-01 \
  --end-date 2024-12-31 \
  --userid YOUR_SUPERMAG_USERNAME \
  --output-dir data/raw/supermag/
```

Notes:

- If `--stations` is omitted, station defaults should follow the implementation in `src/download/supermag.py`.
- Re-running download scripts should be safe if the scripts are idempotent.
- Use overwrite flags such as `--force` only when you explicitly want to replace existing files.

If manifest files are included in the repository, document them here once finalized.

## Reproducibility notes

This repository is designed for reproducible verification, but not all upstream data can be redistributed directly. In particular, SuperMAG access is controlled by provider policies, and full historical reconstruction depends on user-specific credentials.

For that reason, the recommended verification path for instructors is the smoke test under `data/test/`, while the full-data path is provided for complete reconstruction by authorized users.

## Commands Run
* `python3 -m src.tests.generate_synthetic_smoke_test_data --start-date 2015-01-01 --end-date 2015-04-30 --data-root data/test --seed 42`
* `python3 -m src.tests.generate_subset_smoke_test_data --start-date 2015-01-01 --end-date 2015-04-30 --input-root data/raw --data-root data/test`

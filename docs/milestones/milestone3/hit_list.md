# Task list

## 1. Download data

### GOES XRS
[x] `src/download/goes_xrs.py`
* **Summary:**Download legacy GOES-15 and modern GOES-R XRS 1-minute average .nc files from:
 	* NOAA/NCEI archive URLs defined in `src/download/goes_config.py`
* **Usage:** `uv run src/download/goes_xrs.py`
    ```
    Download GOES XRS .nc files for a date range.

	options:
		-h, --help            show this help message and exit
		--satellites SATELLITES [SATELLITES ...]
		--start-date START_DATE YYYY-MM-DD
		--end-date END_DATE   YYYY-MM-DD
		--output-dir OUTPUT_DIR
		--force
	```
* **Script Steps**
* Step 1: Import libraries, append current path to sys.path, import GOES_SOURCES, and define filename regex constants.
  	* MISSION_SPAN_RE extracts _sYYYYMMDD_eYYYYMMDD_ date spans from GOES-R XRS filenames.
  	* YEARLY_RE extracts _yYYYY_ from legacy yearly GOES-15 XRS filenames.
* Step 2: Parse CLI arguments and convert --start-date / --end-date strings into native date objects.
* Step 3: Loop over each requested satellite.
  	* **IMPORTANT:** Check if the satellite exists in GOES_SOURCES and has an "xray" configuration.
  	* Skip satellites with no XRS config.
* Step 4: Fetch all available .nc filenames from the satellite XRS base_url using curl.
* Step 5: Filter remote filenames to files that intersect the requested date range.
  	* Mission-span files are kept if their encoded start/end interval overlaps the requested range.
  	* Yearly files are kept if their encoded year falls between start_date.year and end_date.year.
* Step 6: For each matched file, build the full download URL and call download(url, outdir, force).
  	* If --force is not passed, existing local files are skipped.
  	* Otherwise, the file is downloaded with curl into data/raw/goes_xrs/{satellite}/.
* Step 7: Catch satellite-level errors and print a failure message without stopping the full run.
* **Leakage and Timing Notes**
  	* This is raw archive download only; no direct ML leakage issue is visible.
  	* File-level filtering may download records outside the requested date range, especially for mission-span files. Downstream cleaning should enforce record-level time filtering.
  	* Archive science files may not reflect real-time operational latency.

### OMNI
[] `src/download/omni.py`
  * **note**: DNE currently but `src/download/omni.md` details how to download data using web UI
* **IMPORTANT:** creating this script is not high prioity since data is accessible at `data/raw/omni`
  * **Summary:** Download 1-minute OMNI solar wind / IMF data from NASA OMNIWeb. 
* **Source:** https://omniweb.gsfc.nasa.gov/form/omni_min_def.html 
* **Expected output:** data/raw/omni/omni_min{YYYY}.lst 
* **Manual Steps** 
* Step 1: Go to OMNIWeb 1-min data form: * https://omniweb.gsfc.nasa.gov/form/omni_min_def.html 
* Step 2: Select: 
	* Select activity: Create file 
	* Select resolution: 1-min averaged 
	* Start: 20150101 
	* Stop: 20241231 
	* Step 3: Select required timing, quality, magnetic field, plasma, and derived variables 
	* Step 4: Click Submit * Step 5: Right click the ASCII output link and save as: 
		* `data/raw/omni/omni_min{YYYY}.lst` 

* Script TODO
* Optional future script should automate the OMNIWeb request and save yearly .lst files into data/raw/omni


### GOES MAG
[x] `src/download/goes_mag.py`
* **Summary:** Download legacy(GOES15) and modern(GOES16,GOES17,GOES18) magnometer data from:
* data.ngdc.noaa.gov and data.ncei.noaa.gov
  * **Usage:** `uv run src/download/goes_mag.py --help`
```
Download GOES MAG .nc files for a date range.

options:
 -h, --help            show this help message and exit
 --satellites SATELLITES [SATELLITES ...]
 --start-date START_DATE YYYY-MM-DD
 --end-date END_DATE YYYY-MM-DD
 --output-dir OUTPUT_DIR
 --force
```
* **Script Steps**
* Step 1: Import libraries, append current path to sys.path, and define script CONSTANTS
	* `DAILY_RE` matches valid `.nc` filenames and extracts their dates at the URL
* Step 2: Parse arguments passed and convert start/end date strings into native date objects
* Step 3: Loop over each target satellite specified in the arguments
	* Check if the satellite and its "mag" configuration exist in `GOES_SOURCES` (skip if missing)
* Step 4: Iterate through the date range chunked by year and month pairs
* Step 5: Construct the remote month URL `{base_url}/{year}/{month}/` and fetch all available `.nc` filenames using `curl` and regex
* Step 6: Filter the fetched filenames, keeping only those with timestamps that fall strictly within the start and end date range
* Step 7: For each matched file, use the `download(url, outdir, force)` function
	* If `--force` isn't passed, it skips files that already exist locally
	* Otherwise, it runs `curl` to download the file into a satellite-specific output directory


### SWARM
[x] `src/download/swarm.py`
* **Summary:** Download daily SWARM A/B/C `MAGx_LR_1B` magnetic field data from VirES using `viresclient`
* **Usage:** `uv run src/download/swarm.py --help`
```
Download daily Swarm MAGx_LR_1B parquet files from VirES.

options:
 -h, --help            show this help message and exit
 --start-date START_DATE YYYY-MM-DD
 --end-date END_DATE   YYYY-MM-DD
 --satellites {A,B,C} [{A,B,C} ...]
 --output-dir OUTPUT_DIR
```
* **Script Steps**
* Step 1: Import libraries and define constants
	* `COLLECTIONS` maps satellites `A/B/C` to VirES collections `SW_OPER_MAG{A/B/C}_LR_1B`
	* `MEASUREMENTS` requests `F`, `B_NEC`, `Flags_F`, and `Flags_B`
	* `AUXILIARIES` requests `Latitude`, `Longitude`, `Radius`, and `Spacecraft`
* Step 2: Parse CLI arguments for date range, satellites, and output directory
* Step 3: Generate a daily date range from `--start-date` to `--end-date`
* Step 4: Loop over each selected satellite and each day in the date range
* Step 5: Build the output path:
	* `{output_dir}/{satellite}/{YYYY}/{MM}/swarm_{satellite}_{YYYYMMDD}.parquet`
	* Skip the day if the parquet file already exists
* Step 6: For each missing day, create a `SwarmRequest`, set the satellite collection, and request selected measurements/auxiliaries from VirES
* Step 7: Convert the returned data to a dataframe and expand `B_NEC` vector values into `B_N`, `B_E`, and `B_C` columns
* Step 8: Add `source_collection`, save the dataframe as parquet, and print row count
* Step 9: Catch per-day download errors and continue processing remaining satellites/days


### SuperMAG
* `DEFAULT_STATIONS = ["YKC", "MEA", "SOD", "ABK"]`
[x] `src/download/supermag.py`
* **Summary:** Download daily SuperMAG station data from the SuperMAG data API
* **Usage:** `uv run src/download/supermag.py --help`
```
Download daily SuperMAG station data.

options:
 -h, --help            show this help message and exit
 --start-date START_DATE  YYYY-MM-DD
 --end-date END_DATE   YYYY-MM-DD
 --stations STATIONS [STATIONS ...]
 --userid USERID
 --flags FLAGS
 --output-dir OUTPUT_DIR
 --force
```
* **Script Steps**
* Step 1: Import libraries and define constants
	* `BASE_URL = "https://supermag.jhuapl.edu/services/data-api.php"`
	* `DEFAULT_STATIONS = ["YKC", "MEA", "SOD", "ABK"]`
	* request timeout, sleep interval, retry count, and retry backoff settings
* Step 2: Parse CLI arguments for date range, stations, SuperMAG userid, flags, output directory, and `--force`
* Step 3: Validate that a userid was provided through `--userid` or `SUPERMAG_USERID`
* Step 4: Split the requested date range into monthly chunks
* Step 5: Loop over each monthly chunk, station, and day
* Step 6: Build the output path:
	* `{output_dir}/{STATION}/{YYYY}/{MM}/supermag_{STATION}_{YYYYMMDD}.parquet`
	* Skip existing files unless `--force` is set
* Step 7: Build the SuperMAG API URL for one station/day using `start`, `extent=86400`, selected `flags`, and `station`
* Step 8: Fetch data with retry handling for temporary network/server errors
* Step 9: Convert JSON response to a dataframe and add `source_station` and `source_url`
* Step 10: Save the dataframe as parquet and print row count
* Step 11: Track failed station/day downloads, continue processing, and print failures at the end

## 2. Clean to interim source tables.

### GOES XRS
[x] `src/clean/interim/goes_xrs.py`
* **Summary:** Clean raw GOES XRS NetCDF files into standardized monthly parquet files
* **Usage:** `uv run src/clean/interim/goes_xrs.py --help`
```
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
```
* **Script Steps**
* Step 1: Collect raw `.nc` files from `data/raw/goes/xray`
* Step 2: Infer satellite from filename, e.g. `g16` -> `goes16`
* Step 3: Detect file type as `yearly`, `mission_span`, or `other`
* Step 4: Open each NetCDF with `xarray`
* Step 5: Normalize `time` to `timestamp`
* Step 6: Keep common XRS columns plus optional GOES-R/legacy-specific columns when present
* Step 7: Cast flag/count columns to nullable integer dtype
* Step 8: Apply optional date and satellite filters
* Step 9: Merge files per satellite, preferring `yearly` over `mission_span` on duplicate timestamps
* Step 10: Write monthly parquet files to:
	* `data/interim/goes_xrs/{satellite}/{YYYY}/{satellite}_{YYYYMM}.parquet`

### OMNI
[] `src/clean/interim/omni.py`
* **Note:** DNE currently
* **Summary:** Clean raw OMNI 1-minute data into standardized interim parquet files
* **Expected Input:** `data/raw/omni/omni_min{YYYY}.lst`
* **Expected Output:** `data/interim/omni/{YYYY}/omni_{YYYY}{MM}.parquet`
* **Script TODO**
* Parse OMNI fixed-width / ASCII `.lst` files
* Normalize date/time columns to `timestamp`
* Rename OMNI variables to project-standard column names
* Replace OMNI fill values with nulls
* Apply optional date filters
* Write monthly parquet files to `data/interim/omni`

### GOES MAG
[x] `src/clean/interim/goes_mag.py`
* **Summary:** Clean raw GOES magnetometer NetCDF files into standardized monthly parquet files
* **Usage:** `uv run src/clean/interim/goes_mag.py --help`
```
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
```
* **Script Steps**
* Step 1: Collect raw `.nc` files from `data/raw/goes/mag`
* Step 2: Infer satellite from filename, e.g. `g16` -> `goes16`
* Step 3: Detect source type:
	* `goesr_1min` for GOES-R `magn-l2-avg1m`
	* `legacy_hires` for legacy `magn-l2-hires`
* Step 4: Open each NetCDF with `xarray`
* Step 5: Normalize time to `timestamp`
* Step 6: Expand vector variables into `_x`, `_y`, `_z` columns
* Step 7: For legacy hires files, resample to 1-minute cadence
* Step 8: Join/resample orbit latitude, longitude, and radius when available
* Step 9: Apply optional date and satellite filters
* Step 10: Merge monthly frames and drop duplicate `timestamp/sat_id` rows
* Step 11: Write monthly parquet files to:
	* `data/interim/goes_mag/{sat_id}/{YYYY}/{sat_id}_{YYYYMM}.parquet`

### SWARM
[x] `src/clean/interim/swarm.py`
* **Summary:** Clean raw daily Swarm parquet files into standardized daily or monthly interim parquet files
* **Usage:** `uv run src/clean/interim/swarm.py --help`
```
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
```
* **Script Steps**
* Step 1: Find raw files matching `swarm_*.parquet` under `data/raw/swarm`
* Step 2: Rename raw VirES columns to standard names
	* `Timestamp` -> `timestamp`
	* `Latitude/Longitude/Radius` -> `latitude_deg/longitude_deg/radius_m`
	* `F` -> `f_nT`
	* `B_N/B_E/B_C` -> `b_north_nT/b_east_nT/b_center_nT`
* Step 3: Parse and clean timestamps
* Step 4: Sort by timestamp and drop duplicate timestamps
* Step 5: Validate expected output columns
* Step 6: If `--clean-type daily`, mirror raw daily structure into `data/interim/swarm`
* Step 7: If `--clean-type monthly`, group daily files by satellite/year/month
* Step 8: Write monthly parquet files to:
	* `data/interim/swarm/{satellite}/{YYYY}/swarm_{satellite}_{YYYYMM}.parquet`

### SuperMAG
[x] `src/clean/interim/supermag.py`
* **Summary:** Clean raw daily SuperMAG parquet files into standardized daily or monthly interim parquet files
* **Usage:** `uv run src/clean/interim/supermag.py --help`
```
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
```
* **Script Steps**
* Step 1: Find raw files matching `supermag_*.parquet` under `data/raw/supermag`
* Step 2: Convert `tval` Unix seconds to UTC `timestamp`
* Step 3: Standardize station code from `iaga` or `source_station`
* Step 4: Rename location/time metadata:
	* `glon`, `glat`, `mlt`, `mcolat`, `decl`, `sza`
* Step 5: Flatten nested magnetic perturbation components:
	* `N/E/Z["nez"]` -> `dbn_nez_nt`, `dbe_nez_nt`, `dbz_nez_nt`
	* `N/E/Z["geo"]` -> `dbn_geo_nt`, `dbe_geo_nt`, `dbz_geo_nt`
* Step 6: Add source metadata columns
	* `source_station`
	* `source_url`
	* `source_file`
* Step 7: Sort and drop duplicate `station/timestamp` rows
* Step 8: If `--clean-type daily`, mirror raw daily structure into `data/interim/supermag`
* Step 9: If `--clean-type monthly`, group daily files by station/year/month
* Step 10: Write monthly parquet files to:
	* `data/interim/supermag/{STATION}/{YYYY}/supermag_{STATION}_{YYYYMM}.parquet`

## 3. Source-level interim EDA.

### GOES XRS
[x] `src/eda/interim/goes_xrs.py`
* **Summary:** Run file-level EDA on interim GOES XRS monthly parquet files, with optional detailed reports and plots
* **Usage:** `uv run src/eda/interim/goes_xrs.py --help`
```
EDA for interim GOES XRS parquet files.

options:
 -h, --help            show this help message and exit
 --root ROOT
 --fig-root FIG_ROOT
 --satellites [SATELLITES ...]
                       Optional sat filters like goes15 goes16
 --show-file-details
 --make-plots
```
* **Default Input:** `data/interim/goes_xrs`
* **Default Output:** `data/figures/eda/interim/goes_xrs`
* **Script Steps**
* Step 1: Collect interim GOES XRS parquet files from `data/interim/goes_xrs`
* Step 2: Optionally filter files by satellite, e.g. `goes15`, `goes16`
* Step 3: For each file, compute file-level coverage summary:
	* row count
	* expected 1-minute row count from timestamp bounds
	* row delta
	* duplicate timestamp count
	* timestamp start/end
	* number of columns
	* number of source file types
* Step 4: Summarize important XRS columns when present:
	* `xrsa_flux`, `xrsb_flux`
	* `xrsa_flag`, `xrsb_flag`
	* `xrsa_num`, `xrsb_num`
	* electron correction columns
* Step 5: If `--show-file-details` is enabled, print:
	* shape
	* timestamp range
	* duplicate timestamp count
	* null fractions
	* constant/single-valued columns
	* flag distributions
	* count-variable summaries
* Step 6: If `--make-plots` is enabled, save plots for each file:
	* XRS flux time series on log scale
	* null fraction by column
	* flag distributions
	* count distributions
* Step 7: Write figures to:
	* `data/figures/eda/interim/goes_xrs/{satellite}/{YYYY}/`

### OMNI
[x] `src/eda/interim/omni.py`
* **Summary:** Run EDA on interim OMNI parquet files, focusing on monthly coverage, fill values, timestamp gaps, and key solar wind variables
* **Usage:** `uv run src/eda/interim/omni.py --help`
```
EDA for interim OMNI parquet files.

options:
 -h, --help            show this help message and exit
 --input-dir INPUT_DIR
                       Directory containing yearly subdirectories of OMNI parquet files
 --output-dir OUTPUT_DIR
                       Directory for EDA figures and summary CSVs
```
* **Default Input:** `data/interim/omni`
* **Default Output:** `data/figures/eda/interim/omni`
* **Script Steps**
* Step 1: Load all interim OMNI parquet files from yearly subdirectories under `data/interim/omni`
* Step 2: Add source metadata:
	* `source_file`
	* `source_year_dir`
* Step 3: Normalize `datetime` and derive:
	* `month`
	* `year_month`
* Step 4: Compute monthly row coverage:
	* observed rows
	* expected 1-minute rows
	* row difference
	* coverage fraction
	* min/max datetime per month
* Step 5: Compute timestamp gap table from unique datetimes
* Step 6: Summarize OMNI fill values for each known raw variable:
	* fill count
	* fill fraction
	* actual null count
	* raw min/median/max
* Step 7: Compute numeric summaries after masking fill values
* Step 8: Compute monthly fill-value fractions by column
* Step 9: Compute monthly feature summaries for key variables:
	* `bz_gsm_nT`
	* `bt_nT`
	* `speed_km_s`
	* `proton_density_n_cc`
	* `flow_pressure_nPa`
	* `percent_interpolation`
	* `timeshift_sec`
* Step 10: Save summary CSVs:
	* `monthly_row_counts.csv`
	* `timestamp_gaps.csv`
	* `fill_value_summary.csv`
	* `numeric_summary_non_fill.csv`
	* `monthly_feature_summary.csv`
	* `monthly_fill_summary.csv`
* Step 11: Save EDA figures:
	* `monthly_row_counts.png`
	* `timestamp_gap_histogram.png`
	* `monthly_key_variable_summary.png`
	* `fill_fraction_heatmap.png`
	* `key_variable_distributions_non_fill.png`

### GOES MAG
[x] `src/eda/interim/goes_mag.py`
* **Summary:** Run file-level EDA on interim GOES magnetometer monthly parquet files, with optional detailed reports and plots
* **Usage:** `uv run src/eda/interim/goes_mag.py --help`
```
EDA for interim GOES MAG parquet files.

options:
 -h, --help            show this help message and exit
 --root ROOT
 --fig-root FIG_ROOT
 --satellites [SATELLITES ...]
                       Optional sat filters like goes15 goes16
 --show-file-details
 --make-plots
```
* **Default Input:** `data/interim/goes_mag`
* **Default Output:** `data/figures/eda/interim/goes_mag`
* **Script Steps**
* Step 1: Collect interim GOES MAG parquet files from `data/interim/goes_mag`
* Step 2: Optionally filter files by satellite, e.g. `goes15`, `goes16`
* Step 3: For each file, compute file-level coverage summary:
	* row count
	* expected 1-minute row count from timestamp bounds
	* row delta
	* duplicate timestamp count
	* timestamp start/end
	* number of columns
* Step 4: Summarize key MAG columns when present:
	* `b_total_nT`
	* `num_points`
	* `b_quality`
	* `dqf`
	* `quality`
	* `method`
	* orbit radius/longitude columns
* Step 5: Summarize vector group missingness for groups like:
	* `b_epn`
	* `b_gse`
	* `b_gsm`
	* `b_vdh`
	* `b_eci`
* Step 6: If `--show-file-details` is enabled, print:
	* shape
	* timestamp range
	* duplicate timestamp count
	* null fractions
	* all-null columns
	* constant/single-valued columns
	* quality/method distributions
	* orbit summaries
	* vector group nullness
* Step 7: If `--make-plots` is enabled, save plots for each file:
	* magnetic field time series
	* null fraction by column
	* quality/count distributions
	* orbit sanity plots
* Step 8: Write figures to:
	* `data/figures/eda/interim/goes_mag/{sat_id}/{YYYY}/`

### SWARM
[x] `src/eda/interim/swarm.py`
* **Summary:** Run EDA on interim Swarm parquet files, focusing on monthly coverage, missingness, flags, timestamp gaps, and magnetic field distributions
* **Usage:** `uv run src/eda/interim/swarm.py --help`
```
Basic EDA for interim Swarm parquet files.

options:
 -h, --help            show this help message and exit
 --input-dir INPUT_DIR
                       Directory containing interim Swarm parquet files
 --output-dir OUTPUT_DIR
                       Directory for EDA outputs
```
* **Default Input:** `data/interim/swarm`
* **Default Output:** `data/figures/eda/interim/swarm`
* **Script Steps**
* Step 1: Load all interim Swarm parquet files matching `swarm_*.parquet`
* Step 2: Add `source_file` metadata from each parquet filename
* Step 3: Normalize `timestamp` and derive monthly grouping column
* Step 4: Sort records by `satellite` and `timestamp`
* Step 5: Compute monthly row coverage by satellite:
	* observed rows
	* expected 1-second rows
	* row difference
	* coverage fraction
	* min/max timestamp per month
* Step 6: Compute monthly missingness for key magnetic field columns:
	* `f_nT`
	* `b_north_nT`
	* `b_east_nT`
	* `b_center_nT`
* Step 7: Compute flag distributions for:
	* `flags_f`
	* `flags_b`
* Step 8: Compute timestamp gap table per satellite
* Step 9: Compute numeric summaries for:
	* `f_nT`
	* `b_north_nT`
	* `b_east_nT`
	* `b_center_nT`
	* `radius_m`
* Step 10: Save summary CSVs:
	* `monthly_row_summary.csv`
	* `monthly_missingness_summary.csv`
	* `flag_summary.csv`
	* `timestamp_gaps.csv`
	* `numeric_summary.csv`
* Step 11: Save EDA figures:
	* `monthly_row_counts.png`
	* `timestamp_gap_histogram.png`
	* `monthly_missing_f.png`

### SuperMAG
[] `src/eda/interim/supermag.py`
* **Note:** DNE currently
* **Summary:** Source-level interim EDA for SuperMAG has not been implemented yet
* **Expected Input:** `data/interim/supermag`
* **Expected Output:** `data/figures/eda/interim/supermag`
* **Script TODO**
* Load interim SuperMAG daily/monthly parquet files
* Summarize monthly row coverage by station
* Check duplicate `station/timestamp` rows
* Analyze timestamp gaps per station
* Summarize missingness for magnetic perturbation columns:
	* `dbn_nez_nt`
	* `dbe_nez_nt`
	* `dbz_nez_nt`
	* `dbn_geo_nt`
	* `dbe_geo_nt`
	* `dbz_geo_nt`
* Summarize station metadata coverage:
	* `glon_deg`
	* `glat_deg`
	* `mlt_hour`
	* `mcolat_deg`
	* `decl_deg`
	* `sza_deg`
* Save source-level EDA CSVs and diagnostic figures

## 4. Source-specific preprocess:
* cadence conversion to 1 minute,
* flag-aware filtering/masking rules,
* coordinate/model preparation,
* ChaosMagPy residual computation for Swarm if used. notebooks.vires

### GOES XRS
[x] `src/preprocess/goes_xrs.py`
* **Summary:** Preprocess interim GOES XRS monthly parquet files into standardized 1-minute source tables
* **Usage:** `uv run src/preprocess/goes_xrs.py --help`
```
Preprocess interim GOES XRS parquet files.

options:
 -h, --help            show this help message and exit
 --input-root INPUT_ROOT
 --output-root OUTPUT_ROOT
 --satellites [SATELLITES ...]
                       Optional sat filters like goes15 goes16
```
* **Default Input:** `data/interim/goes_xrs`
* **Default Output:** `data/preprocessed/goes_xrs`
* **Output Pattern:** `data/preprocessed/goes_xrs/{sat_id}/{YYYY}/{sat_id}_{YYYYMM}.parquet`
* **Script Steps**
* Step 1: Collect monthly interim GOES XRS parquet files
* Step 2: Optionally filter by satellite, e.g. `goes15`, `goes16`
* Step 3: Ensure a standardized `sat_id` column exists
* Step 4: Drop source metadata columns not needed downstream:
	* `source_file`
	* `source_file_type`
	* `satellite`
* Step 5: Normalize `timestamp`
* Step 6: Reindex each file to complete 1-minute cadence
* Step 7: Label source type:
	* `goesr` if GOES-R electron-correction fields are present
	* `legacy` otherwise
* Step 8: Keep core XRS columns:
	* `xrsa_flux`
	* `xrsb_flux`
	* `xrsa_flag`
	* `xrsb_flag`
	* `xrsa_num`
	* `xrsb_num`
* Step 9: Preserve GOES-R optional columns when present:
	* `xrsa_flux_electrons`
	* `xrsb_flux_electrons`
	* `electron_correction_flag`
* Step 10: Build flag-aware validity masks:
	* legacy valid flags: `0`, `1`
	* GOES-R valid flags: `0`, `1`, `2`
	* outputs:
		* `xrsa_valid`
		* `xrsb_valid`
* Step 11: Add electron-correction indicator:
	* `has_electron_correction`
* Step 12: Compute XRS flux ratio:
	* `xray_flux_ratio = xrsb_flux / xrsa_flux`
	* only when both fluxes are positive
* Step 13: Standardize numeric, nullable integer, and boolean dtypes
* Step 14: Write monthly preprocessed parquet files

### OMNI
[x] `src/preprocess/omni.py`
* **Note:** This script currently performs raw OMNI `.lst` to monthly parquet conversion and writes to `data/interim/omni`, not `data/preprocessed/omni`
* **Summary:** Convert yearly OMNI 1-minute ASCII `.lst` files into monthly parquet files
* **Usage:** `uv run src/preprocess/omni.py --help`
```
Convert yearly OMNI .lst files into monthly parquet files.

options:
 -h, --help            show this help message and exit
 --input-dir INPUT_DIR
                       Directory containing omni_min_YYYY.lst files
 --output-dir OUTPUT_DIR
                       Directory to write monthly parquet files
```
* **Default Input:** `data/raw/omni`
* **Default Output:** `data/interim/omni`
* **Output Pattern:** `data/interim/omni/{YYYY}/omni_{YYYYMM}.parquet`
* **Script Steps**
* Step 1: Collect raw files matching `omni_min_*.lst`
* Step 2: Read whitespace-delimited OMNI files with fixed column names
* Step 3: Keep rows with valid 4-digit year values
* Step 4: Convert date/time fields:
	* `year`
	* `doy`
	* `hour`
	* `minute`
* Step 5: Convert OMNI science columns to numeric values
* Step 6: Build timestamp columns:
	* `datetime`
	* `date`
	* `yyyymm`
* Step 7: Group rows by month
* Step 8: Write monthly parquet files under yearly directories
* **TODO / Pipeline Note**
* A true OMNI source-specific preprocess step may still be needed to:
	* mask known OMNI fill values
	* standardize timestamp name to `timestamp`
	* write to `data/preprocessed/omni`
	* create validity masks for solar wind / IMF features

### GOES MAG
[x] `src/preprocess/goes_mag.py`
* **Summary:** Preprocess interim GOES magnetometer monthly parquet files into standardized 1-minute source tables
* **Usage:** `uv run src/preprocess/goes_mag.py --help`
```
Preprocess interim GOES MAG parquet files.

options:
 -h, --help            show this help message and exit
 --input-root INPUT_ROOT
 --output-root OUTPUT_ROOT
 --satellites [SATELLITES ...]
                       Optional sat filters like goes15 goes16
```
* **Default Input:** `data/interim/goes_mag`
* **Default Output:** `data/preprocessed/goes_mag`
* **Output Pattern:** `data/preprocessed/goes_mag/{sat_id}/{YYYY}/{sat_id}_{YYYYMM}.parquet`
* **Script Steps**
* Step 1: Collect monthly interim GOES MAG parquet files
* Step 2: Optionally filter by satellite, e.g. `goes15`, `goes16`
* Step 3: Ensure a standardized `sat_id` column exists
* Step 4: Drop source metadata columns not needed downstream:
	* `source_file`
	* `source_type`
* Step 5: Normalize `timestamp`
* Step 6: Reindex each file to complete 1-minute cadence
* Step 7: Harmonize orbit columns from GOES-R or legacy naming
* Step 8: Label source type:
	* `goesr` if `b_quality` or `dqf` exists
	* `legacy` otherwise
* Step 9: Harmonize quality fields into:
	* `quality_summary`
* Step 10: Keep core magnetic vector columns:
	* `b_gsm_x`, `b_gsm_y`, `b_gsm_z`
	* `b_vdh_x`, `b_vdh_y`, `b_vdh_z`
* Step 11: Preserve optional columns when present:
	* `b_total_nT`
	* `num_points`
	* `method`
	* `dqf`
	* orbit latitude/longitude/radius columns
* Step 12: Apply conservative GEO orbit sanity checks:
	* radius between `4.0e7` and `4.3e7` meters
	* longitude between `-180` and `180`
	* latitude between `-90` and `90`
* Step 13: Create `mag_valid` indicator from available magnetic field columns
* Step 14: Drop all-null non-protected columns
* Step 15: Standardize numeric, nullable integer, and boolean dtypes
* Step 16: Write monthly preprocessed parquet files

### SWARM
[x] `src/preprocess/swarm_1min.py`
* **Summary:** Aggregate cleaned interim Swarm magnetic field data to 1-minute cadence before CHAOS residual computation
* **Usage:** `uv run src/preprocess/swarm_1min.py --help`
```
Aggregate monthly Swarm interim parquet files to vectorized 1-minute cadence.

options:
 -h, --help            show this help message and exit
 --input-dir INPUT_DIR
                       Directory containing monthly cleaned Swarm parquet files
 --output-dir OUTPUT_DIR
                       Directory for 1-minute pre-CHAOS Swarm parquet files
 --force               Overwrite existing output files.
```
* **Default Input:** `data/interim/swarm`
* **Default Output:** `data/preprocessed/swarm_1min`
* **Output Pattern:** `data/preprocessed/swarm_1min/{satellite}/{YYYY}/swarm_{satellite}_{YYYYMM}_1min.parquet`
* **Script Steps**
* Step 1: Find monthly interim Swarm parquet files
* Step 2: Parse and sort timestamps
* Step 3: Floor timestamps to 1-minute bins
* Step 4: Convert numeric columns:
	* latitude
	* longitude
	* radius
	* scalar field `F`
	* NEC vector components
	* quality flags
* Step 5: Average geographic position and magnetic field values per minute
* Step 6: Use circular mean for longitude via sine/cosine averaging
* Step 7: Count valid samples per 1-minute bin:
	* `n_valid_f_1min`
	* `n_valid_b_north_1min`
	* `n_valid_b_east_1min`
	* `n_valid_b_center_1min`
	* `n_valid_1min_points`
* Step 8: Preserve maximum flag values per minute:
	* `flags_f_max`
	* `flags_b_max`
* Step 9: Add 1-minute completeness metrics:
	* `n_rows_1min_total`
	* `f_missing_frac_1min`
	* `b_missing_frac_1min`
* Step 10: Write 1-minute pre-CHAOS parquet files

[x] `src/preprocess/swarm_chaos.py`
* **Summary:** Compute CHAOS model magnetic field components and Swarm residuals from 1-minute Swarm files
* **Usage:** `uv run src/preprocess/swarm_chaos.py --help`
```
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
```
* **Default Input:** `data/preprocessed/swarm_1min`
* **Default Output:** `data/preprocessed/swarm_chaos`
* **Default CHAOS Model:** `models/chaos/CHAOS-8.5.mat`
* **Default RC Index:** `models/chaos/RC_index.h5`
* **Output Pattern:** `data/preprocessed/swarm_chaos/{satellite}/{YYYY}/swarm_{satellite}_{YYYYMM}_1min_chaos.parquet`
* **Script Steps**
* Step 1: Find 1-minute Swarm files matching `swarm_*_1min.parquet`
* Step 2: Ensure the CHAOS RC index file exists
* Step 3: Optionally download RC index if missing
* Step 4: Load CHAOS `.mat` model with ChaosMagPy
* Step 5: Convert Swarm coordinates for CHAOS:
	* timestamp -> MJD2000
	* radius meters -> radius kilometers
	* latitude -> colatitude/theta
	* longitude -> phi
* Step 6: Compute CHAOS components:
	* time-dependent internal field
	* static internal field
	* GSM external field
	* SM external field
* Step 7: Convert spherical CHAOS components to local NEC convention:
	* north
	* east
	* center
* Step 8: Add modeled magnetic field columns:
	* `chaos_total_*`
	* `chaos_internal_*`
	* `chaos_external_*`
* Step 9: Compute Swarm residuals:
	* observed minus total CHAOS field
	* observed minus internal CHAOS field
* Step 10: Write CHAOS-enhanced Swarm parquet files

### SuperMAG
[] `src/preprocess/supermag.py`
* **Note:** DNE currently
* **Summary:** SuperMAG source-specific preprocessing has not been implemented yet
* **Expected Input:** `data/interim/supermag`
* **Expected Output:** `data/preprocessed/supermag`
* **Script TODO**
* Reindex station data to expected cadence if needed
* Apply station-level missingness and duplicate checks
* Decide whether to use NEZ, GEO, or both component systems
* Build validity masks for perturbation components
* Standardize station metadata columns
* Write monthly preprocessed parquet files


## 5. Preprocessed-source EDA, if needed for sanity.
* quick and dirty quality check is fine for this

### GOES XRS
[] `src/eda/preprocessed/goes_xrs.py`
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/goes_xrs`
* **Expected Output:** `data/figures/eda/preprocessed/goes_xrs`
* **EDA TODO**
* Confirm complete 1-minute cadence after reindexing
* Check `xrsa_valid` and `xrsb_valid` fractions by satellite/month
* Plot `xrsa_flux`, `xrsb_flux`, and `xray_flux_ratio`
* Check missingness introduced by reindexing
* Compare GOES-R vs legacy coverage
* Summarize electron-correction availability

### OMNI
[] `src/eda/preprocessed/omni.py`
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/omni`
* **Expected Output:** `data/figures/eda/preprocessed/omni`
* **EDA TODO**
* Confirm OMNI preprocessed output exists
* Check 1-minute cadence coverage
* Verify known fill values were masked
* Summarize missingness for IMF and plasma variables
* Plot key variables:
	* `bz_gsm_nT`
	* `bt_nT`
	* `speed_km_s`
	* `proton_density_n_cc`
	* `flow_pressure_nPa`

### GOES MAG
[] `src/eda/preprocessed/goes_mag.py`
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/goes_mag`
* **Expected Output:** `data/figures/eda/preprocessed/goes_mag`
* **EDA TODO**
* Confirm complete 1-minute cadence after reindexing
* Check `mag_valid` fraction by satellite/month
* Summarize missingness in:
	* `b_total_nT`
	* `b_gsm_x`, `b_gsm_y`, `b_gsm_z`
	* `b_vdh_x`, `b_vdh_y`, `b_vdh_z`
* Validate orbit sanity filtering:
	* radius
	* longitude
	* latitude
* Plot magnetic field components and quality summaries

### SWARM
[] `src/eda/preprocessed/swarm_1min.py`
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/swarm_1min`
* **Expected Output:** `data/figures/eda/preprocessed/swarm_1min`
* **EDA TODO**
* Confirm 1-minute aggregation row counts
* Check per-minute sample counts:
	* `n_rows_1min_total`
	* `n_valid_1min_points`
* Summarize missing fractions:
	* `f_missing_frac_1min`
	* `b_missing_frac_1min`
* Plot mean magnetic field components
* Check flag maxima distributions:
	* `flags_f_max`
	* `flags_b_max`

[] `src/eda/preprocessed/swarm_chaos.py`
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/swarm_chaos`
* **Expected Output:** `data/figures/eda/preprocessed/swarm_chaos`
* **EDA TODO**
* Confirm CHAOS model columns are populated
* Check residual distributions:
	* `residual_total_b_north_nT`
	* `residual_total_b_east_nT`
	* `residual_total_b_center_nT`
	* `residual_internal_b_north_nT`
	* `residual_internal_b_east_nT`
	* `residual_internal_b_center_nT`
* Plot observed vs CHAOS-modeled components
* Check for extreme residual outliers
* Summarize residuals by satellite/month

### SuperMAG
[] `src/eda/preprocessed/supermag.py`
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/supermag`
* **Expected Output:** `data/figures/eda/preprocessed/supermag`
* **EDA TODO**
* Add after `src/preprocess/supermag.py` exists
* Check station/month coverage
* Summarize component missingness
* Plot perturbation components by station
* Check duplicate and missing timestamps

## 6. Time-safe fusion into station-time master table.

[] `src/fusion/data_fusion.py`
* **Note:** DNE currently
* **Summary:** Build a leakage-safe station-time master table by fusing ground-station rows with Sun/L1/GEO/LEO source data using only information available at or before each forecast initialization time.
* **Expected Inputs**
* `data/preprocessed/goes_xrs`
* `data/preprocessed/omni`
* `data/preprocessed/goes_mag`
* `data/preprocessed/swarm_chaos` or `data/preprocessed/swarm_1min`
* `data/preprocessed/supermag`
* **Expected Output**
* `data/fused/station_time_master/{YYYY}/station_time_master_{YYYYMM}.parquet`
* **Primary Index**
* `timestamp`
* `station`
* **Core Design Rule**
* All joins must be **time-safe**:
	* no future source values
	* no centered rolling windows
	* no use of target-window information
	* use backward/as-of joins only
* **Script TODO**
* Step 1: Load preprocessed SuperMAG station-time table as the base grid
	* one row per `station/timestamp`
	* expected 1-minute cadence if available
* Step 2: Add station metadata:
	* `glon_deg`
	* `glat_deg`
	* `mlt_hour`
	* `mcolat_deg`
	* `decl_deg`
	* `sza_deg`
* Step 3: Compute or ingest station-level target/proxy columns:
	* `dbn_nez_nt`
	* `dbe_nez_nt`
	* `dbz_nez_nt`
	* candidate `gic_proxy`
	* candidate `abs_dbdt`
	* candidate `horizontal_dbdt`
* Step 4: Join OMNI variables by exact timestamp or backward as-of timestamp
	* `bz_gsm_nT`
	* `bt_nT`
	* `speed_km_s`
	* `proton_density_n_cc`
	* `flow_pressure_nPa`
	* `timeshift_sec`
	* `percent_interpolation`
* Step 5: Join GOES XRS by timestamp/satellite
	* either keep all GOES satellites wide
	* or choose preferred operational satellite per timestamp
	* include XRS validity/missingness flags
* Step 6: Join GOES MAG by timestamp/satellite
	* keep GEO magnetic context features
	* include `mag_valid`
	* include orbit/freshness metadata if useful
* Step 7: Join Swarm LEO data using time-safe nearest-past/as-of logic
	* enforce max lookback tolerance, e.g. 30–120 minutes
	* include freshness columns:
		* `swarm_last_seen_min`
		* `swarm_has_recent_pass`
		* `swarm_time_since_observation_min`
	* optionally aggregate by station proximity or global recent-pass summary
* Step 8: Add source-level missingness flags
	* `omni_missing`
	* `goes_xrs_missing`
	* `goes_mag_missing`
	* `swarm_missing`
* Step 9: Add source freshness columns where relevant
* Step 10: Preserve provenance columns:
	* source availability flags
	* selected GOES satellite IDs
	* selected Swarm satellite IDs if applicable
* Step 11: Write monthly fused parquet files to `data/fused/station_time_master`


## 7. Fused-data EDA.

[] `src/eda/fused/inspect.py`
* **Note:** DNE currently
* **Summary:** Inspect fused station-time master tables for coverage, missingness, duplicated keys, source availability, target distributions, and obvious leakage risks.
* **Expected Input**
* `data/fused/station_time_master`
* **Expected Output**
* `data/figures/fused`
* **Output Files**
* CSV tables and diagnostic plots should be saved to:
	* `data/figures/fused`
* **Script TODO**
* Step 1: Load fused monthly parquet files
* Step 2: Validate unique station-time key:
	* no duplicate `station/timestamp`
* Step 3: Summarize row coverage by:
	* month
	* station
	* magnetic latitude band
* Step 4: Compute source availability fractions:
	* OMNI availability
	* GOES XRS availability
	* GOES MAG availability
	* Swarm availability
	* SuperMAG target availability
* Step 5: Summarize missingness by source group
* Step 6: Summarize target/proxy distributions:
	* `gic_proxy`
	* `abs_dbdt`
	* threshold exceedance labels if already present
* Step 7: Plot monthly/station coverage heatmaps
* Step 8: Plot source availability through time
* Step 9: Plot target distribution and tail behavior
* Step 10: Plot event-rate by station and month
* Step 11: Save summary CSVs:
	* `station_month_coverage.csv`
	* `source_availability_summary.csv`
	* `missingness_by_source.csv`
	* `target_distribution_summary.csv`
	* `event_rate_by_station_month.csv`
* Step 12: Save diagnostic figures:
	* `coverage_heatmap_station_month.png`
	* `source_availability_timeseries.png`
	* `target_distribution.png`
	* `event_rate_station_month.png`


## 8. Feature engineering

* lags, rolling windows, coupling functions, local-time features, missingness flags.

[] `src/features/engineering.py`
* **Note:** DNE currently
* **Summary:** Convert fused station-time rows into leakage-safe feature tables for classification and regression.
* **Expected Input**
* `data/fused/station_time_master`
* **Expected Output**
* `data/features/engineered/{YYYY}/features_{YYYYMM}.parquet`
* **Core Leakage Rule**
* Features at time `t` may only use values observed at or before `t`.
* Labels for horizon `t+h` must be created separately and never used in feature calculations.
* **Script TODO**
* Step 1: Load fused monthly station-time master files
* Step 2: Sort by:
	* `station`
	* `timestamp`
* Step 3: Create local-time features:
	* magnetic local time sine/cosine
	* universal time sine/cosine
	* day-of-year sine/cosine
* Step 4: Create OMNI physics/coupling features:
	* southward IMF:
		* `bz_south_nT = max(0, -bz_gsm_nT)`
	* solar wind electric field proxy:
		* `ey_mV_m`
	* dynamic pressure transforms
	* Newell coupling function candidate:
		* `newell_phi`
	* Akasofu epsilon candidate if desired
* Step 5: Create lag features for key variables:
	* OMNI:
		* `bz_gsm_nT`
		* `bt_nT`
		* `speed_km_s`
		* `flow_pressure_nPa`
		* `proton_density_n_cc`
	* GOES XRS:
		* `xrsa_flux`
		* `xrsb_flux`
		* `xray_flux_ratio`
	* GOES MAG:
		* `b_total_nT`
		* `b_gsm_x/y/z`
	* SuperMAG/GIC proxy history:
		* current and past-only values only
* Step 6: Recommended lag windows:
	* 1 minute
	* 5 minutes
	* 10 minutes
	* 30 minutes
	* 60 minutes
	* 120 minutes
* Step 7: Create rolling-window statistics using past-only windows:
	* rolling mean
	* rolling std
	* rolling min/max
	* rolling slope/rate-of-change
	* rolling absolute max
* Step 8: Recommended rolling windows:
	* 5 minutes
	* 10 minutes
	* 30 minutes
	* 60 minutes
* Step 9: Create missingness/freshness features:
	* source missing flags
	* time since last valid OMNI
	* time since last valid GOES XRS
	* time since last valid GOES MAG
	* time since last Swarm observation
* Step 10: Create station/static features:
	* geographic latitude/longitude
	* magnetic latitude or colatitude
	* station code encoded later by ML pipeline
* Step 11: Create forecast labels:
	* classification target:
		* `y_event_t_plus_60`
	* regression target:
		* `y_gic_proxy_t_plus_60`
	* use station-wise forward shift only
* Step 12: Add label metadata:
	* `forecast_horizon_min = 60`
	* `target_time = timestamp + 60 minutes`
* Step 13: Drop rows where target is unavailable
* Step 14: Write monthly engineered feature parquet files

[] `src/features/inspection.py`
* **Note:** DNE currently
* **Summary:** Inspect engineered features for quality, leakage risk, feature availability, event rates, and train/validation/test split suitability.
* **Expected Input**
* `data/features/engineered`
* **Expected Output**
* `data/figures/features`
* **Role**
* half EDA
* half feature quality control
* half leakage inspection
* half train/test period selection
* **Script TODO**
* Step 1: Load engineered feature files
* Step 2: Verify no duplicate `station/timestamp` rows
* Step 3: Verify `target_time > timestamp`
* Step 4: Verify lag/rolling columns are past-only
* Step 5: Check target leakage suspects:
	* columns containing future target values
	* accidental use of shifted labels
	* centered rolling windows
	* post-event station disturbance features
* Step 6: Summarize feature missingness by:
	* source group
	* station
	* month
* Step 7: Summarize classification event rate by:
	* station
	* month
	* year
	* magnetic latitude band
* Step 8: Summarize regression target distribution
* Step 9: Identify candidate train/validation/test periods
	* train: earlier years
	* validation: recent pre-test year/period
	* test: final held-out period, e.g. 2024
* Step 10: Save inspection CSVs:
	* `feature_missingness_summary.csv`
	* `event_rate_by_station_month.csv`
	* `target_distribution_summary.csv`
	* `candidate_split_summary.csv`
	* `leakage_check_report.csv`
* Step 11: Save diagnostic figures:
	* `event_rate_by_month.png`
	* `event_rate_by_station.png`
	* `feature_missingness_heatmap.png`
	* `target_distribution.png`
	* `split_timeline.png`


## 9. Build ML-ready dataset

* this is product of `data/fused` and `src/features/engineering.py` and `src/features/inspection.py`

[] `src/dataset/build_ml_dataset.py`
* **Note:** DNE currently
* **Summary:** Package engineered features into reproducible ML-ready train/validation/test datasets for classification and regression.
* **Expected Input**
* `data/features/engineered`
* optionally split definitions from `src/features/inspection.py`
* **Expected Output**
* `data/ml/classification`
* `data/ml/regression`
* `data/ml/metadata`
* **Recommended Output Files**
* `data/ml/classification/train.parquet`
* `data/ml/classification/val.parquet`
* `data/ml/classification/test.parquet`
* `data/ml/regression/train.parquet`
* `data/ml/regression/val.parquet`
* `data/ml/regression/test.parquet`
* `data/ml/metadata/feature_columns.json`
* `data/ml/metadata/target_columns.json`
* `data/ml/metadata/split_config.json`
* `data/ml/metadata/dataset_summary.csv`
* **Script TODO**
* Step 1: Load engineered feature parquet files
* Step 2: Apply final feature-column whitelist/blacklist
* Step 3: Remove non-feature columns from `X`
	* `timestamp`
	* `target_time`
	* raw future target columns
	* labels not associated with the active task
* Step 4: Preserve metadata columns separately:
	* `timestamp`
	* `target_time`
	* `station`
	* `year`
	* `month`
* Step 5: Define split periods using explicit date ranges
	* train period
	* validation period
	* held-out test period
* Step 6: Enforce time-based split only
	* no random split
	* no station-time leakage across split boundaries
* Step 7: Build classification dataset:
	* target: `y_event_t_plus_60`
* Step 8: Build regression dataset:
	* target: `y_gic_proxy_t_plus_60`
* Step 9: Optionally filter rows with unavailable target labels
* Step 10: Save split parquet files
* Step 11: Save feature and target metadata
* Step 12: Save dataset summary:
	* rows by split
	* stations by split
	* event rates by split
	* target distribution by split
	* feature count
	* missingness summary


## 10. Build Models

### Model 1: Persistence Baseline

[] `src/models/baselines/persistence.py`
* **Description:** Predict that the future disturbance label at `t+60` matches the current or most recent observed label.
* **Model:** Persistence rule
* **Model Reasoning:** Establishes the minimum operational baseline. Any trained model that fails to beat persistence provides no operational value.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* **Expected Output**
* `data/models/persistence`
* `data/reports/models/persistence`
* **Evaluation Metric**
* HSS
* ROC AUC if probabilistic score is defined
* Brier Skill Score
* **Success Criteria**
* All learned models should exceed persistence on the held-out test set
* **Script TODO**
* Build persistence predictions from current event label or most recent known label
* Evaluate on validation and test periods
* Save predictions:
	* `val_predictions.parquet`
	* `test_predictions.parquet`
* Save metrics:
	* `metrics.json`
	* `confusion_matrix.csv`

### Model 2: Climatology Baseline

[] `src/models/baselines/climatology.py`
* **Description:** Predict the unconditional event probability derived from the training period event rate.
* **Model:** Climatology baseline
* **Model Reasoning:** Required reference for Brier Skill Score. BSS is defined relative to climatology, so this must be explicitly computed and reported.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* **Expected Output**
* `data/models/climatology`
* `data/reports/models/climatology`
* **Evaluation Metric**
* Brier Score
* denominator/reference for Brier Skill Score
* **Success Criteria**
* Serves as the probabilistic calibration floor
* **Script TODO**
* Compute training-set base event rate
* Predict constant probability for validation/test rows
* Save predictions and metrics
* Export climatology Brier Score for downstream BSS calculation

### Model 3: Logistic Regression

[] `src/models/classification/logistic_regression.py`
* **Description:** Linear probabilistic classifier on the engineered feature matrix with L2 regularization.
* **Model:** Logistic Regression
* `sklearn`
* `solver='saga'`
* `class_weight='balanced'`
* regularization strength tuned on validation HSS
* **Model Reasoning:** Establishes the linear ceiling and provides an interpretable coefficient-level view of which features contribute.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* **Expected Output**
* `data/models/logistic_regression`
* `data/reports/models/logistic_regression`
* **Evaluation Metric**
* HSS
* ROC AUC
* Brier Skill Score
* Precision/Recall at HSS-optimal threshold
* **Success Criteria**
* Outperform persistence
* Provide a stable linear comparison point for LightGBM and LSTM
* **Script TODO**
* Load ML-ready classification splits
* Build preprocessing pipeline:
	* imputation if needed
	* scaling
	* one-hot or categorical encoding for station if used
* Tune regularization strength on validation HSS
* Sweep decision threshold on validation set
* Save trained model
* Save predictions, coefficients, metrics, and selected threshold

### Model 4: Regime-Context Model

[] `src/models/regime/context_model.py`
* **Description:** Infer solar wind or geomagnetic regime probabilities from OMNI-derived features and append soft regime probabilities as context features.
* **Model Options**
* Gaussian Mixture Model
* weakly supervised LightGBM regime classifier
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* OMNI-derived feature subset from engineered features
* **Expected Output**
* `data/models/regime_context`
* `data/features/regime_context`
* `data/reports/models/regime_context`
* **Model Reasoning**
* Encodes system state explicitly:
	* quiet
	* CIR-driven
	* CME-driven
	* storm recovery
* Supports stratified evaluation by storm driver/regime
* **Evaluation Metric**
* Silhouette score or BIC for unsupervised path
* downstream ΔHSS of Models 5 and 6 with vs. without regime features
* **Success Criteria**
* Regime probabilities produce `ΔHSS > 0.02`
* or provide scientifically meaningful stratification of errors
* **Script TODO**
* Select OMNI/state features
* Fit regime model on train period only
* Infer soft regime probabilities for train/val/test
* Save regime feature parquet files
* Save model diagnostics
* Optionally rebuild ML-ready datasets with regime features appended

### Model 5: LightGBM Main Model

[] `src/models/classification/lightgbm_main.py`
* **Description:** Primary nonlinear classifier on fused Sun/L1/GEO/LEO/ground feature matrix.
* **Model:** `lightgbm.LGBMClassifier`
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* optionally `data/features/regime_context`
* **Expected Output**
* `data/models/lightgbm_main`
* `data/reports/models/lightgbm_main`
* `data/figures/models/lightgbm_main`
* **Model Reasoning**
* Strong tabular model
* Handles mixed source availability
* Handles missing values natively
* Supports SHAP-based source attribution
* Computationally efficient for threshold tuning and ablations
* **False-positive Mitigation Strategy**
* tune `scale_pos_weight` in range `5–20`
* sweep decision threshold on validation PR curve
* select threshold by maximum HSS
* apply isotonic probability calibration
* tune against HSS rather than accuracy
* **Evaluation Metric**
* HSS, primary
* ROC AUC
* Brier Skill Score
* Precision/Recall at operational threshold
* reliability diagram
* confusion matrix
* **Success Criteria**
* `HSS > 0.35` on 2024 test set
* `BSS > 0.10` relative to climatology
* `Precision > 0.50` at HSS-optimal threshold
* outperforms Models 1–3
* **Script TODO**
* Load ML-ready classification splits
* Optionally append regime probabilities
* Tune hyperparameters on validation period
* Tune decision threshold on validation HSS
* Calibrate probabilities with validation/calibration split
* Evaluate on held-out test period
* Save model, predictions, metrics, threshold, feature importances
* Save SHAP outputs grouped by source:
	* OMNI
	* GOES XRS
	* GOES MAG
	* Swarm
	* SuperMAG/history
	* station/local-time features

### Model 6: LSTM

[] `src/models/sequence/lstm_classifier.py`
* **Description:** Temporal sequence model trained on fixed-length lookback windows for one-hour-ahead binary classification.
* **Model:** LSTM with dropout/recurrent dropout and focal loss
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* or sequence tensors from:
	* `data/ml/sequence`
* **Expected Output**
* `data/models/lstm_classifier`
* `data/reports/models/lstm_classifier`
* `data/figures/models/lstm_classifier`
* **Model Reasoning**
* Learns temporal structure end-to-end
* May capture higher-order evolution of:
	* southward Bz excursions
	* pressure impulses
	* rapid disturbance growth
* Provides comparison against tabular lag/rolling feature approach
* **Evaluation Metric**
* HSS
* ROC AUC
* Brier Skill Score
* Precision/Recall
* DeLong test on AUC versus LightGBM if implemented
* **Success Criteria**
* `HSS >= Model 5` on 2024 test set
* still informative if lower, because it characterizes whether temporal memory adds skill
* **Script TODO**
* Build sequence windows with past-only lookback
* Recommended lookbacks:
	* 60 minutes
	* 120 minutes
	* 180 minutes
* Ensure windows do not cross split boundaries
* Train LSTM with focal loss
* Tune threshold on validation HSS
* Evaluate on test set
* Save predictions, metrics, model weights, and training curves


## 11. Leakage-safe modeling and evaluation

[] `src/evaluation/evaluate_models.py`
* **Note:** DNE currently
* **Summary:** Centralized evaluation script for all classification and regression models using identical split definitions, thresholds, metrics, and reporting.
* **Expected Inputs**
* model prediction files from:
	* `data/reports/models/*/val_predictions.parquet`
	* `data/reports/models/*/test_predictions.parquet`
* climatology baseline metrics
* split metadata from:
	* `data/ml/metadata/split_config.json`
* **Expected Outputs**
* `data/reports/evaluation`
* `data/figures/evaluation`
* **Core Leakage Checks**
* train/validation/test periods do not overlap
* no random split used for temporal forecasting
* validation threshold selected before test evaluation
* calibration fitted without test data
* scaler/imputer/model preprocessing fitted on train only
* feature windows are past-only
* target is shifted forward by forecast horizon
* no rows where feature timestamp exceeds target timestamp
* **Classification Metrics**
* HSS
* ROC AUC
* PR AUC
* Brier Score
* Brier Skill Score versus climatology
* Precision
* Recall
* F1
* confusion matrix
* reliability curve
* **Regression Metrics**
* MAE
* RMSE
* bias
* Pearson/Spearman correlation
* tail-error metrics for high-disturbance periods
* **Stratified Evaluation**
* by station
* by month/year
* by magnetic latitude band
* by local time sector
* by event regime if Model 4 is available
* by source availability/missingness state
* **Script TODO**
* Step 1: Load model predictions
* Step 2: Validate prediction schema:
	* `timestamp`
	* `target_time`
	* `station`
	* `y_true`
	* `y_prob` or `y_pred`
* Step 3: Apply fixed validation-selected thresholds to test predictions
* Step 4: Compute global metrics
* Step 5: Compute stratified metrics
* Step 6: Compare models against persistence and climatology
* Step 7: Save summary tables:
	* `classification_metrics_summary.csv`
	* `regression_metrics_summary.csv`
	* `metrics_by_station.csv`
	* `metrics_by_month.csv`
	* `metrics_by_regime.csv`
	* `model_comparison.csv`
* Step 8: Save figures:
	* `roc_curves.png`
	* `precision_recall_curves.png`
	* `reliability_diagram.png`
	* `confusion_matrices.png`
	* `hss_by_station.png`
	* `event_timeline_predictions.png`

[] `src/evaluation/leakage_audit.py`
* **Note:** DNE currently
* **Summary:** Standalone audit script to verify that all feature, split, and prediction artifacts satisfy time-safe forecasting constraints.
* **Expected Inputs**
* `data/features/engineered`
* `data/ml`
* `data/reports/models`
* **Expected Output**
* `data/reports/evaluation/leakage_audit_report.csv`
* `data/reports/evaluation/leakage_audit_report.md`
* **Script TODO**
* Check timestamp monotonicity by station
* Check target horizon consistency
* Check split boundaries
* Check duplicate keys
* Check suspicious feature names:
	* `future`
	* `lead`
	* `target`
	* `t_plus`
	* centered rolling indicators
* Check preprocessing fit metadata where available
* Emit pass/warn/fail report

### 12. Second Progress Report
[] `docs/milestone3/slides.tex
[] `notebooks/`

#### Background
* **Summary:** Project context + model details. Create slides and video presentation

##### Context
* **Team id:** say group 6, working solo, and brief about me
* **Problem Statement:** polished from *Milestone 2* deliverable
* **Dataset:** description of dataset sources
* **Pipeline and EDA Summary:**

##### Model(s)
* **Model Structure**
* **Feature Identification**
* **Training data used**
* **Evaluation and intermediate results**
* **Tuning(to whatever extent done)**
* **Testing and test results**
* **Result interpretation**

##### Progress Update
* Goals at start vs where you are now
* **Progress against goals**
* **Gap between where you wanted vs where you are**
* **Risk from gap**
* **Plan to mitigate risk**

##### Video Recording
* **Summary:** Slides + Code walk through and demo

###### Part A: Present you slides
* All parts of you presentation
* 10 to 12 minutes
* *Make sure to practice and make it a work of art*

###### Part B: Code Walkthrough + Live demo
* Using git repo: *how well organized?*
* Live demo the tests: *have scripts to generate plots so they can be shown during live demo*
* 10 minutes max



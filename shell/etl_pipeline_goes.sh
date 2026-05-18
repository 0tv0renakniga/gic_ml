#!/usr/bin/env bash
set -euo pipefail

START_DATE=""
END_DATE=""
FORCE=0
SATELLITES=()

RAW_GOES_MAG_DIR="data/raw/goes/mag"
RAW_GOES_XRAY_DIR="data/raw/goes/xray"
INTERIM_GOES_MAG_DIR="data/interim/goes_mag"
INTERIM_GOES_XRS_DIR="data/interim/goes_xrs"
PREPROC_GOES_MAG_DIR="data/preprocessed/goes_mag"
PREPROC_GOES_XRAY_DIR="data/preprocessed/goes_xray"

usage() {
  cat <<EOF
Usage:
  bash shell/etl_pipeline_goes.sh --start-date YYYY-MM-DD --end-date YYYY-MM-DD [--satellites goes15 goes16 ...] [--force]

Description:
  Runs the GOES ETL pipeline in this order:
    1. Download GOES MAG raw NetCDF
    2. Download GOES XRS raw NetCDF
    3. Clean GOES MAG into interim parquet
    4. Clean GOES XRS into interim parquet
    5. Preprocess GOES MAG into preprocessed parquet
    6. Preprocess GOES XRS into preprocessed parquet

Options:
  --start-date   Inclusive start date, format YYYY-MM-DD
  --end-date     Inclusive end date, format YYYY-MM-DD
  --satellites   Optional list, e.g. goes15 goes16
  --force        Force redownload for download scripts
  -h, --help     Show this help message
EOF
}

log() {
  echo
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_cmd() {
  log "RUN: $*"
  "$@"
}

validate_date() {
  local value="$1"
  if ! [[ "$value" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    echo "ERROR: invalid date format '$value' (expected YYYY-MM-DD)" >&2
    exit 1
  fi
}

if [[ $# -eq 0 ]]; then
  usage
  exit 1
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --start-date)
      START_DATE="${2:-}"
      shift 2
      ;;
    --end-date)
      END_DATE="${2:-}"
      shift 2
      ;;
    --satellites)
      shift
      while [[ $# -gt 0 ]] && [[ ! "$1" =~ ^-- ]]; do
        SATELLITES+=("$1")
        shift
      done
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$START_DATE" || -z "$END_DATE" ]]; then
  echo "ERROR: --start-date and --end-date are required" >&2
  usage
  exit 1
fi

validate_date "$START_DATE"
validate_date "$END_DATE"

if [[ ${#SATELLITES[@]} -eq 0 ]]; then
  SATELLITES=("goes15" "goes16")
fi

log "Starting GOES ETL pipeline"
log "start-date: $START_DATE"
log "end-date:   $END_DATE"
log "satellites: ${SATELLITES[*]}"
log "force:      $FORCE"

mkdir -p \
  "$RAW_GOES_MAG_DIR" \
  "$RAW_GOES_XRAY_DIR" \
  "$INTERIM_GOES_MAG_DIR" \
  "$INTERIM_GOES_XRS_DIR" \
  "$PREPROC_GOES_MAG_DIR" \
  "$PREPROC_GOES_XRAY_DIR"

DOWNLOAD_MAG_CMD=(
  uv run src/download/goes_mag.py
  --start-date "$START_DATE"
  --end-date "$END_DATE"
  --output-dir "$RAW_GOES_MAG_DIR"
  --satellites "${SATELLITES[@]}"
)

DOWNLOAD_XRAY_CMD=(
  uv run src/download/goes_xray.py
  --start-date "$START_DATE"
  --end-date "$END_DATE"
  --output-dir "$RAW_GOES_XRAY_DIR"
  --satellites "${SATELLITES[@]}"
)

if [[ "$FORCE" -eq 1 ]]; then
  DOWNLOAD_MAG_CMD+=(--force)
  DOWNLOAD_XRAY_CMD+=(--force)
fi

CLEAN_MAG_CMD=(
  uv run src/clean/goes_mag.py
  --raw-dir "$RAW_GOES_MAG_DIR"
  --output-dir "$INTERIM_GOES_MAG_DIR"
  --satellites "${SATELLITES[@]}"
  --start-date "$START_DATE"
  --end-date "$END_DATE"
)

CLEAN_XRAY_CMD=(
  uv run src/clean/goes_xray.py
  --raw-dir "$RAW_GOES_XRAY_DIR"
  --output-dir "$INTERIM_GOES_XRS_DIR"
  --satellites "${SATELLITES[@]}"
  --start-date "$START_DATE"
  --end-date "$END_DATE"
)

PREPROC_MAG_CMD=(
  uv run src/preprocess/goes_mag.py
  --input-root "$INTERIM_GOES_MAG_DIR"
  --output-root "$PREPROC_GOES_MAG_DIR"
  --satellites "${SATELLITES[@]}"
)

PREPROC_XRAY_CMD=(
  uv run src/preprocess/goes_xray.py
  --input-root "$INTERIM_GOES_XRS_DIR"
  --output-root "$PREPROC_GOES_XRAY_DIR"
  --satellites "${SATELLITES[@]}"
)

run_cmd "${DOWNLOAD_MAG_CMD[@]}"
run_cmd "${DOWNLOAD_XRAY_CMD[@]}"
run_cmd "${CLEAN_MAG_CMD[@]}"
run_cmd "${CLEAN_XRAY_CMD[@]}"
run_cmd "${PREPROC_MAG_CMD[@]}"
run_cmd "${PREPROC_XRAY_CMD[@]}"

log "GOES ETL pipeline completed successfully."

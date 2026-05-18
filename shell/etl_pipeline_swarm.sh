#!/usr/bin/env bash
set -euo pipefail

START_DATE=""
END_DATE=""
FORCE=0
DOWNLOAD_RC_IF_MISSING=0
SATELLITES=()

RAW_SWARM_DIR="data/raw/swarm"
INTERIM_SWARM_DIR="data/interim/swarm"
PREPROC_SWARM_1MIN_DIR="data/preprocessed/swarm_1min"
PREPROC_SWARM_CHAOS_DIR="data/preprocessed/swarm_chaos"

CHAOS_MAT_FILE="models/chaos/CHAOS-8.5.mat"
RC_INDEX_FILE="models/chaos/RC_index.h5"

usage() {
  cat <<EOF
Usage:
  bash shell/etl_pipeline_swarm.sh --start-date YYYY-MM-DD --end-date YYYY-MM-DD [options]

Description:
  Runs the Swarm ETL pipeline in this order:
    1. Download raw daily Swarm MAGx_LR_1B parquet files
    2. Clean raw daily files into interim monthly parquet files
    3. Aggregate monthly interim files to 1-minute cadence
    4. Compute CHAOS model/residual fields

Options:
  --start-date              Inclusive start date, format YYYY-MM-DD
  --end-date                Inclusive end date, format YYYY-MM-DD
  --satellites              Optional list, e.g. A B C
  --raw-dir                 Root directory for raw downloaded Swarm parquet files
  --interim-dir             Root directory for cleaned interim monthly Swarm parquet files
  --preproc-1min-dir        Output directory for 1-minute Swarm parquet files
  --preproc-chaos-dir       Output directory for CHAOS-enhanced Swarm parquet files
  --chaos-mat-file          Path to CHAOS .mat model file
  --rc-index-file           Path to RC index HDF5 file
  --download-rc-if-missing  Download RC index if missing
  --force                   Overwrite outputs where supported
  -h, --help                Show this help message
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
    --raw-dir)
      RAW_SWARM_DIR="${2:-}"
      shift 2
      ;;
    --interim-dir)
      INTERIM_SWARM_DIR="${2:-}"
      shift 2
      ;;
    --preproc-1min-dir)
      PREPROC_SWARM_1MIN_DIR="${2:-}"
      shift 2
      ;;
    --preproc-chaos-dir)
      PREPROC_SWARM_CHAOS_DIR="${2:-}"
      shift 2
      ;;
    --chaos-mat-file)
      CHAOS_MAT_FILE="${2:-}"
      shift 2
      ;;
    --rc-index-file)
      RC_INDEX_FILE="${2:-}"
      shift 2
      ;;
    --download-rc-if-missing)
      DOWNLOAD_RC_IF_MISSING=1
      shift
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
  SATELLITES=("A" "B" "C")
fi

log "Starting Swarm ETL pipeline"
log "start-date:              $START_DATE"
log "end-date:                $END_DATE"
log "satellites:              ${SATELLITES[*]}"
log "raw-dir:                 $RAW_SWARM_DIR"
log "interim-dir:             $INTERIM_SWARM_DIR"
log "preproc-1min-dir:        $PREPROC_SWARM_1MIN_DIR"
log "preproc-chaos-dir:       $PREPROC_SWARM_CHAOS_DIR"
log "chaos-mat-file:          $CHAOS_MAT_FILE"
log "rc-index-file:           $RC_INDEX_FILE"
log "download-rc-if-missing:  $DOWNLOAD_RC_IF_MISSING"
log "force:                   $FORCE"

mkdir -p \
  "$RAW_SWARM_DIR" \
  "$INTERIM_SWARM_DIR" \
  "$PREPROC_SWARM_1MIN_DIR" \
  "$PREPROC_SWARM_CHAOS_DIR"

DOWNLOAD_CMD=(
  uv run src/download/swarm.py
  --start-date "$START_DATE"
  --end-date "$END_DATE"
  --output-dir "$RAW_SWARM_DIR"
  --satellites "${SATELLITES[@]}"
)

CLEAN_CMD=(
  uv run src/clean/interm/swarm.py
  --input-dir "$RAW_SWARM_DIR"
  --output-dir "$INTERIM_SWARM_DIR"
  --clean-type monthly
)

PREPROC_1MIN_CMD=(
  uv run src/preprocess/swarm_1min.py
  --input-dir "$INTERIM_SWARM_DIR"
  --output-dir "$PREPROC_SWARM_1MIN_DIR"
)

PREPROC_CHAOS_CMD=(
  uv run src/preprocess/swarm_chaos.py
  --input-dir "$PREPROC_SWARM_1MIN_DIR"
  --output-dir "$PREPROC_SWARM_CHAOS_DIR"
  --chaos-mat-file "$CHAOS_MAT_FILE"
  --rc-index-file "$RC_INDEX_FILE"
)

if [[ "$DOWNLOAD_RC_IF_MISSING" -eq 1 ]]; then
  PREPROC_CHAOS_CMD+=(--download-rc-if-missing)
fi

if [[ "$FORCE" -eq 1 ]]; then
  CLEAN_CMD+=(--force)
  PREPROC_1MIN_CMD+=(--force)
  PREPROC_CHAOS_CMD+=(--force)
fi

run_cmd "${DOWNLOAD_CMD[@]}"
run_cmd "${CLEAN_CMD[@]}"
run_cmd "${PREPROC_1MIN_CMD[@]}"
run_cmd "${PREPROC_CHAOS_CMD[@]}"

log "Swarm ETL pipeline completed successfully."

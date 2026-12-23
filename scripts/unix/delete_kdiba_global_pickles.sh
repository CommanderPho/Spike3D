#!/usr/bin/env bash
# Delete kdiba session global pickles and other stale decoder/shuffle caches on scratch + Turbo.
# Leaves loadedSessPickle* and recomputed_inst_fr_comps* (spike-rate caches, not decoder-floor products).
# Dry run by default. To actually delete: bash delete_kdiba_global_pickles.sh --execute
set -euo pipefail

DRY_RUN=1
for arg in "$@"; do
  case "$arg" in
    --execute)
      DRY_RUN=0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: bash $0 [--execute]" >&2
      exit 1
      ;;
  esac
done

ROOTS=(
  '/scratch/kdiba_root/kdiba99/halechr/Data'   # scratch write root (may resolve to /gpfs/accounts/...)
  '/nfs/turbo/umms-kdiba/Data'                 # Turbo discovery / staging source
)

SESSIONS=(
  'KDIBA/gor01/one/2006-6-08_14-26-15'
  'KDIBA/gor01/one/2006-6-09_1-22-43'
  'KDIBA/gor01/one/2006-6-12_15-55-31'
  'KDIBA/gor01/two/2006-6-07_16-40-19'
  'KDIBA/gor01/two/2006-6-08_21-16-25'
  'KDIBA/gor01/two/2006-6-09_22-24-40'
  'KDIBA/gor01/two/2006-6-12_16-53-46'
  'KDIBA/vvp01/one/2006-4-09_17-29-30'
  'KDIBA/vvp01/two/2006-4-09_16-40-54'
  'KDIBA/vvp01/one/2006-4-10_12-25-50'
  'KDIBA/vvp01/two/2006-4-10_12-58-3'
  'KDIBA/pin01/one/fet11-01_12-58-54'
  'KDIBA/pin01/one/11-02_17-46-44'
  'KDIBA/pin01/one/11-03_12-3-25'
)

n_found=0
n_deleted=0

delete_path() {
  local p="$1"
  n_found=$((n_found + 1))
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY  %s\n' "$p"
  else
    rm -rf -- "$p"
    printf 'DEL  %s\n' "$p"
    n_deleted=$((n_deleted + 1))
  fi
}

session_key_from_rel() {
  local rel="$1"
  local rest="${rel#KDIBA/}"
  printf 'kdiba_%s\n' "${rest//\//_}"
}

delete_globs() {
  local p
  local -A seen=()
  shopt -s nullglob
  for p in "$@"; do
    if [[ -n "${seen[$p]:-}" ]]; then
      continue
    fi
    seen[$p]=1
    delete_path "$p"
  done
  shopt -u nullglob
}

echo "DRY_RUN=$DRY_RUN"
for root in "${ROOTS[@]}"; do
  echo "===== $root ====="
  if [[ ! -d "$root" ]]; then
    echo "MISSING root: $root"
    continue
  fi

  for rel in "${SESSIONS[@]}"; do
    out_dir="$root/$rel/output"
    if [[ ! -d "$out_dir" ]]; then
      echo "no output dir: $out_dir"
    else
      delete_globs \
        "$out_dir"/global_computation_results*.pkl \
        "$out_dir"/global_computation_results*.pkltmp \
        "$out_dir"/*global_computation_results*.pkltmp \
        "$out_dir"/global_computation_results*_split \
        "$out_dir"/pipeline_*.h5 \
        "$out_dir"/pipeline_*.pkl \
        "$out_dir"/pipeline_results*.h5 \
        "$out_dir"/pipeline_results*.pkl \
        "$out_dir"/*shuffle* \
        "$out_dir"/*shuf* \
        "$out_dir"/*wcorr* \
        "$out_dir"/*decoded* \
        "$out_dir"/*DecodingResults* \
        "$out_dir"/*EpochComputations* \
        "$out_dir"/*fully_generic_result*
    fi
  done

  collected_dir="$root/Output/collected_outputs"
  if [[ ! -d "$collected_dir" ]]; then
    echo "no collected_outputs dir: $collected_dir"
  else
    echo "----- collected_outputs: $collected_dir -----"
    for rel in "${SESSIONS[@]}"; do
      session_key="$(session_key_from_rel "$rel")"
      delete_globs \
        "$collected_dir"/*"${session_key}"* \
        "$collected_dir"/figures/*"${session_key}"* \
        "$collected_dir"/*/*"${session_key}"*
    done
  fi
done

echo "found=$n_found deleted=$n_deleted dry_run=$DRY_RUN"
if [[ "$DRY_RUN" == "1" ]]; then
  echo "Re-run with: bash $0 --execute"
fi

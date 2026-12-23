#!/usr/bin/env bash
# Delete kdiba session global pickles on scratch + Turbo.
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
      continue
    fi

    shopt -s nullglob
    for p in "$out_dir"/global_computation_results*.pkl \
             "$out_dir"/global_computation_results*.pkltmp \
             "$out_dir"/*global_computation_results*.pkltmp \
             "$out_dir"/global_computation_results*_split; do
      delete_path "$p"
    done
    shopt -u nullglob
  done
done

echo "found=$n_found deleted=$n_deleted dry_run=$DRY_RUN"
if [[ "$DRY_RUN" == "1" ]]; then
  echo "Re-run with: bash $0 --execute"
fi

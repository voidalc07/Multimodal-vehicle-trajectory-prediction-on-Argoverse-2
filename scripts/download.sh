#!/usr/bin/env bash
# Download the reproducible 20k-train / 5k-val AV2 motion-forecasting subset.
set -euo pipefail

S3_PREFIX="s3://argoverse/datasets/av2/motion-forecasting"
DATA_ROOT="${DATA_ROOT:-data/raw}"
TRAIN_LIMIT="${TRAIN_LIMIT:-20000}"
VAL_LIMIT="${VAL_LIMIT:-5000}"

if ! command -v s5cmd >/dev/null 2>&1; then
  echo "s5cmd is required. On macOS: brew install s5cmd" >&2
  exit 1
fi

download_split() {
  local split="$1"
  local limit="$2"
  local target_dir="${DATA_ROOT}/${split}"
  local id_file
  local command_file
  id_file="$(mktemp)"
  command_file="$(mktemp)"
  trap 'rm -f "${id_file}" "${command_file}"' RETURN

  mkdir -p "${target_dir}"
  s5cmd --no-sign-request ls "${S3_PREFIX}/${split}/*" \
    | awk '{print $NF}' \
    | sed "s#^${S3_PREFIX}/${split}/##" \
    | cut -d/ -f1 \
    | sort -u \
    | head -n "${limit}" > "${id_file}"

  if [[ "$(wc -l < "${id_file}")" -ne "${limit}" ]]; then
    echo "Expected ${limit} ${split} scenarios; AV2 listing returned fewer." >&2
    exit 1
  fi

  while IFS= read -r scenario_id; do
    printf 'cp "%s/%s/%s/*" "%s/%s/"\n' \
      "${S3_PREFIX}" "${split}" "${scenario_id}" "${target_dir}" "${scenario_id}" >> "${command_file}"
  done < "${id_file}"
  s5cmd --no-sign-request run "${command_file}"
}

download_split train "${TRAIN_LIMIT}"
download_split val "${VAL_LIMIT}"

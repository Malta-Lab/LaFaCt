#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="/mnt/E-SSD/barcelos/steering_vectors/comparisons/CAA"
CLASSIFIER="${SCRIPT_DIR}/4.mlp.py"

DATASETS=(
    "averitec_refuted"
    "averitec_supported"
    "factors_refuted"
    "factors_supported"
    "politifact_refuted"
    "politifact_supported"
)

for model_dir in "${BASE_DIR}"/*/; do
    model="$(basename "${model_dir}")"
    proj_dir="${model_dir}projection"

    if [[ ! -d "${proj_dir}" ]]; then
        echo "Skipping ${model}: no projection/ directory found"
        continue
    fi

    for dataset in "${DATASETS[@]}"; do
        train_csv="${proj_dir}/train_${dataset}_similarities.csv"
        val_csv="${proj_dir}/val_${dataset}_similarities.csv"
        test_csv="${proj_dir}/test_${dataset}_similarities.csv"

        if [[ ! -f "${train_csv}" || ! -f "${val_csv}" || ! -f "${test_csv}" ]]; then
            echo "Skipping ${model}/${dataset}: missing train, validation, or test CSV"
            continue
        fi

        echo "=== ${model} / ${dataset} ==="
        python "${CLASSIFIER}" "${train_csv}" "${val_csv}" "${test_csv}" --classifier mlp
        python "${CLASSIFIER}" "${train_csv}" "${val_csv}" "${test_csv}" --classifier lr
        echo
    done
done

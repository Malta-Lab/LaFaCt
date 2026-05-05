#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE=/mnt/E-SSD/barcelos/steering_vectors
COMPARISONS=$BASE/final_comparisons/CAA
SV_ROOT=$BASE/final_steering_vectors/200_instances

for model_dir in "$COMPARISONS"/*/; do
    model=$(basename "$model_dir")
    proj="$model_dir/projection"

    for train_csv in "$proj"/train_*_refuted_similarities.csv; do
        [ -f "$train_csv" ] || continue

        stem=$(basename "$train_csv" _similarities.csv)   # train_averitec_refuted
        name="${stem#train_}"                             # averitec_refuted

        test_csv="$proj/test_${name}_similarities.csv"
        [ -f "$test_csv" ] || { echo "Skipping $model/$name: missing test CSV"; continue; }

        echo "=== $model / $name ==="
        python "$SCRIPT_DIR/7.train_final_mlp.py" \
            "$train_csv" "$test_csv" \
            --model "$model" \
            --sv-root "$SV_ROOT"
        echo
    done
done

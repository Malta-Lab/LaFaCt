#!/bin/bash
set -e

DS_CREATION="/mnt/E-SSD/barcelos/steering_vectors/ds_creation"

echo "=== Averitec ==="
python "$DS_CREATION/create_averitec_caa_like_dataset.py"

echo "=== PolitiFact ==="
python "$DS_CREATION/create_politifact_caa_like_dataset.py"

echo "=== FACTors ==="
python "$DS_CREATION/create_factors_caa_like_dataset.py"

echo "Done."

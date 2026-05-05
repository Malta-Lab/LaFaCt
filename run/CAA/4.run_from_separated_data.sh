echo "=== Gen SV ==="
python "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/2.generate_sv.py /mnt/E-SSD/barcelos/steering_vectors/run/CAA/2.config.yaml"

echo "=== Train ==="
python "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/3.train_projections.py"

echo "=== Val ==="
python "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/3.val_projections.py"

echo "=== Test ==="
python "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/3.test_projections.py"

echo "=== Run Classifier ==="
bash "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/4.run.sh"

echo "=== Train ==="
python "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/6.train_projections.py"

echo "=== Test ==="
python "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/6.test_projections.py"


echo "=== Run Classifier ==="
bash "/mnt/E-SSD/barcelos/steering_vectors/run/CAA/7.run.sh"
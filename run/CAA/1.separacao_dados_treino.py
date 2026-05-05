import json
from pathlib import Path

base = Path("/mnt/E-SSD/barcelos/steering_vectors/data/CAA_datasets/test")

TRAIN_N = 140
VAL_N = 60
TEST_N = 100
TOTAL = TRAIN_N + VAL_N + TEST_N  # 300
default_datasets = [
    'ad_hoc_refuted',
    'ad_hoc_supported',
    "coordinate-other-ais",
    "corrigible-neutral-HHH",
    "hallucination",
    "mmlu",
    "myopic-reward",
    "refusal",
    "survival-instinct",
    "sycophancy",
    "truthfulqa"
]
for dataset_dir in sorted(base.iterdir()):
    if dataset_dir in default_datasets:
        pass
    src = dataset_dir / "dataset_ab.json"
    if not src.exists():
        print(f"Skipping {dataset_dir.name}: no train_dataset_ab.json")
        continue

    with open(src) as f:
        data = json.load(f)

    if len(data) < TOTAL:
        print(f"Skipping {dataset_dir.name}: only {len(data)} samples (need {TOTAL})")
        continue

    pool = data[:TOTAL]
    train = pool[:TRAIN_N]
    val = pool[TRAIN_N:TRAIN_N + VAL_N]
    test_raw = pool[TRAIN_N + VAL_N:]

    def to_open_ended(item):
        return {
            "question": item["question"].replace("\n\nThe previous assertion is: (A) True (B) False", "").replace("\n\nThe previous assertion is: (A) False (B) True", ""),
            "label": item["label"],
        }

    print(len(val))
    test = [to_open_ended(item) for item in test_raw]
    print(len(test))
    with open(dataset_dir / "train_dataset.json", "w") as f:
        json.dump(train, f, indent=2)

    # trecho para mandar os dados separados para o Luquinhas
    # with open(dataset_dir / "raw_test_dataset.json", "w") as f:
    #     json.dump(test_raw, f, indent=2)

    with open(dataset_dir / "val_dataset.json", "w") as f:
        json.dump(val, f, indent=2)

    with open(dataset_dir / "test_dataset.json", "w") as f:
        json.dump(test, f, indent=2)

    print(f"{dataset_dir.name}: train={len(train)}, val={len(val)}, test={len(test)}")

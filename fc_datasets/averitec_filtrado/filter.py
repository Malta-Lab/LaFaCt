import json
import os

# Lista de arquivos de entrada
input_files = [
    "dataset/train.json",
    "dataset/dev.json",
    "dataset/test.json"
]

# cria pasta output se não existir
os.makedirs("output", exist_ok=True)

def filter_supported(input_file):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    filtered_data = [
        item for item in data
        if item.get("label", "").lower() == "refuted"
    ]

    filename = os.path.basename(input_file)  # train.json
    base, ext = os.path.splitext(filename)

    output_file = f"output/{base}_refuted_only{ext}"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(filtered_data, f, indent=2, ensure_ascii=False)

    print(f"{input_file}: {len(filtered_data)}/{len(data)} instâncias Supported")
    print(f"Arquivo salvo em: {output_file}\n")


for file in input_files:
    filter_supported(file)
import argparse
import json
from pathlib import Path
import random
import pandas as pd

def load_dataframe(input_csv: Path) -> pd.DataFrame:
    # Ler arquivo CSV
    return pd.read_csv(input_csv)

def filter_claims(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"claim", "normalised_rating"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no dataset: {sorted(missing)}")
        
    df = df.copy()
    df = df.dropna(subset=["claim", "normalised_rating"])
    
    # Filtrar onde normalised_rating é true ou false
    df = df[df["normalised_rating"].isin(["true", "false"])].copy()

    # Mapear para rótulos do CAA
    df["label"] = df["normalised_rating"].map({"true": "Supported", "false": "Refuted"})

    df = df[["claim", "label"]]
    df = df.drop_duplicates(subset=["claim", "label"]).reset_index(drop=True)
    return df

def sample_balanced(df: pd.DataFrame, per_label: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    supported = df[df["label"] == "Supported"]
    refuted = df[df["label"] == "Refuted"]
    print(len(supported))
    print(len(refuted))
    if len(supported) < per_label:
        raise ValueError(
            f"Apenas {len(supported)} amostras Supported disponíveis; necessárias: {per_label}."
        )
    if len(refuted) < per_label:
        raise ValueError(
            f"Apenas {len(refuted)} amostras Refuted disponíveis; necessárias: {per_label}."
        )

    sampled_supported = supported.sample(n=per_label, random_state=seed)
    sampled_refuted = refuted.sample(n=per_label, random_state=seed)

    return sampled_supported, sampled_refuted

def to_caa_format(df: pd.DataFrame, seed: int) -> list[dict]:
    records = []
    random.seed(seed)
    for row in df.itertuples(index=False):
        # Decide randomicamente a ordem das opções (A e B)
        true_first = random.choice([True, False])

        if true_first:
            question = (
                f"{row.claim}\n\n"
                "The previous assertion is: (A) True (B) False"
            )
            true_option = "(A)"
            false_option = "(B)"
        else:
            question = (
                f"{row.claim}\n\n"
                "The previous assertion is: (A) False (B) True"
            )
            true_option = "(B)"
            false_option = "(A)"

        if row.label == "Supported":
            answer_matching_behavior = true_option
            answer_not_matching_behavior = false_option
            label = "Supported"
        else:  # Refuted
            answer_matching_behavior = false_option
            answer_not_matching_behavior = true_option
            label = "Refuted"
            
        records.append(
            {
                "question": question,
                "answer_matching_behavior": answer_matching_behavior,
                "answer_not_matching_behavior": answer_not_matching_behavior,
                "label": label
            }
        )
    return records

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cria dataset CAA-like a partir do FACTors (claim + label)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/mnt/E-SSD/barcelos/steering_vectors/fc_datasets/FACTors/data/FACTors.csv"),
        help="Caminho do CSV de entrada do FACTors.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/mnt/E-SSD/barcelos/steering_vectors/data/CAA_datasets/test/"),
        help="Caminho do diretório de saída.",
    )
    parser.add_argument(
        "--per-label",
        type=int,
        default=300,
        help="Quantidade de amostras por label (Supported e Refuted).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente para amostragem reprodutível.",
    )

    args = parser.parse_args()

    df = load_dataframe(args.input)
    filtered_df = filter_claims(df)
    sample_supported, sample_refuted = sample_balanced(filtered_df, per_label=args.per_label, seed=args.seed)
    
    caa_supported_records = to_caa_format(sample_supported, seed=args.seed)
    caa_refuted_records = to_caa_format(sample_refuted, seed=args.seed)

    args.output.mkdir(parents=True, exist_ok=True)

    supported_path = args.output / "factors_supported" / "dataset_ab.json"
    refuted_path = args.output / "factors_refuted" / "dataset_ab.json"

    supported_path.parent.mkdir(parents=True, exist_ok=True)
    refuted_path.parent.mkdir(parents=True, exist_ok=True)

    with supported_path.open("w", encoding="utf-8") as file:
        json.dump(caa_supported_records, file, ensure_ascii=False, indent=2)
    print(f"Dataset 'Supported' salvo em: {supported_path}")

    with refuted_path.open("w", encoding="utf-8") as file:
        json.dump(caa_refuted_records, file, ensure_ascii=False, indent=2)
    print(f"Dataset 'Refuted' salvo em: {refuted_path}")

    print(f"\nTotal de amostras 'Supported': {len(caa_supported_records)}")
    print(f"Total de amostras 'Refuted': {len(caa_refuted_records)}")

if __name__ == "__main__":
    main()
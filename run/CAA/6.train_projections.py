
from dotenv import load_dotenv
import os

load_dotenv()

# # sobrescreve o que veio do .env
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data import CAADataset
import argparse
torch.cuda.empty_cache()
import torch.nn.functional as F
from pathlib import Path

from methods import load_model_and_tokenizer
import json


def _load_sv(sv_path):
        sv_dict = torch.load(sv_path, map_location="cpu")
        if isinstance(sv_dict, dict) and "direction" in sv_dict:
            return sv_dict["direction"]
        elif isinstance(sv_dict, torch.Tensor):
            return sv_dict
        raise ValueError(f"Unknown format in {sv_path}")

def _compute_similarities(layer, questions_acts, main_vector, method="cos_sim"):
        individual_vectors = questions_acts
        if main_vector.dim() == 1:
            main_vector = main_vector.unsqueeze(0)
        main_vector = main_vector.to(individual_vectors.device)

        if method == "cos_sim":
            similarities = F.cosine_similarity(individual_vectors, main_vector, dim=-1)
        elif method == "projection":
            sv_unit = main_vector / main_vector.norm(dim=-1, keepdim=True)
            similarities = (individual_vectors * sv_unit)
        else:
            raise ValueError(f"Unknown method '{method}'. Choose 'cos_sim' or 'projection'.")

        mean_sim = similarities.mean().item()
        print(f"Layer {layer} [{method}] - Average: {mean_sim:.4f}")
        return {"mean_cosine_similarity": mean_sim, "individual_similarities": similarities.tolist()}


def get_layer_module(model, layer_idx):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        # Llama-3.2: 1b-instruct e 3b-instruct
        # Gemma-3: 270m-it e 1b-it
        # Qwen-3.5: 0.8b, 2b, 4b, 9b -> necessario baixar transformers 5.50dev0 para acessar.
        return model.model.layers[layer_idx]
    elif hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        # Gemma-3: 4b-it e 12b-it
        return model.model.language_model.layers[layer_idx]
    else:
        raise ValueError("Unsupported model architecture")


def extract_activations_all_layers(
    model, tokenizer, prompts, layer_indices,
    token_position=-3, module_name="residual",
):
    """
    Single-pass extraction: registers hooks on all layer indices at once.

    module_name:
        "residual" - hooks on the full layer block; returns [n, hidden_dim]  (CAA, GCAV, ActAdd)
        "self_attn" - hooks on the attention submodule; returns [n, num_heads, head_dim]  (ITI)
        "mlp"       - hooks on the MLP submodule; returns [n, hidden_dim]  (CAA/GCAV with mlp)
    """ 
    layer_activations = {idx: [] for idx in layer_indices}
    handles = []

    for idx in layer_indices:
        target_layer = get_layer_module(model, idx)
        target_module = (
            target_layer if module_name == "residual"
            else getattr(target_layer, module_name)
        )

        def make_hook(l_idx):
            def _hook(_module, _input, output):
                act = output[0] if isinstance(output, tuple) else output     
                layer_activations[l_idx].append(act[:, token_position, :].detach().cpu())
            return _hook

        handles.append(target_module.register_forward_hook(make_hook(idx)))

    try:
        with torch.no_grad():
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                model(**inputs)
    finally:
        for h in handles:
            h.remove()

    return {idx: torch.cat(layer_activations[idx], dim=0) for idx in layer_indices}


model_names = [# "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-1B-Instruct","meta-llama/Llama-3.2-3B-Instruct" ,
               # "google/gemma-3-1b-it", "google/gemma-3-4b-it", "google/gemma-3-270M-it", "google/gemma-3-12b-it",
               #  "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B",
                 "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B" ]
sim_methods = ['projection']
model, tokenizer = None, None
for model_name in model_names:
    if model is not None:
        del model, tokenizer
    torch.cuda.empty_cache()
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    method = "CAA"
    match method:
        case "ITI":
            module_name = "self_attn"
        case _:
            module_name = "residual"

    SV_BASE_DIR = Path("/mnt/E-SSD/barcelos/steering_vectors/final_steering_vectors/200_instances")

    behaviors = ['averitec_refuted', 'averitec_supported', 'factors_refuted','factors_supported', 'politifact_refuted','politifact_supported']
    compared_behaviors = ['averitec_supported',  'averitec_refuted',
                        'factors_supported',      'factors_refuted',
                        'politifact_supported','politifact_refuted']
    token_position = -2
    num_instances = 200
    for sim_method in sim_methods:
        for compared_behavior in compared_behaviors:
            behavior_similarities = {}

            behavior_dir = SV_BASE_DIR / model_name.replace('/', '_') / method / compared_behavior / module_name
            if not behavior_dir.exists():
                print(f"No SVs found for {compared_behavior} at {behavior_dir}, skipping.")
                continue

            sv_by_layer = {}
            for layer_dir in sorted(behavior_dir.glob("layer_*"), key=lambda p: int(p.name.split("_")[1])):
                sv_file = layer_dir / "sv.pt"
                if sv_file.exists():
                    layer_idx = int(layer_dir.name.split("_")[1])
                    sv_by_layer[layer_idx] = _load_sv(sv_file)

            valid_layers = sorted(sv_by_layer.keys())
            if not valid_layers:
                print(f"No valid SVs found for {compared_behavior}, skipping.")
                continue

            for behavior in behaviors:
                print(f"Loading dataset for '{behavior}'...")
                train_ds = CAADataset(data_dir='/mnt/E-SSD/barcelos/steering_vectors/data/CAA_datasets', split="train", behavior=behavior, tokenizer=tokenizer)
                train_questions = train_ds.get_open_ended_prompts(apply_chat_template=True)
                val_ds = CAADataset(data_dir='/mnt/E-SSD/barcelos/steering_vectors/data/CAA_datasets', split="val", behavior=behavior, tokenizer=tokenizer)
                val_questions= val_ds.get_open_ended_prompts(apply_chat_template=True)
                questions = train_questions + val_questions
                questions_samples = questions[-num_instances:]
                
                print(f"Exemplo de frase:{questions_samples[0]}")

                print("Extracting activations for all layers (fast mode)...")
                questions_acts_all = extract_activations_all_layers(model, tokenizer, questions_samples, valid_layers, token_position, module_name=module_name)

                behavior_similarities[behavior] = {}
                for layer in valid_layers:
                    print(f"Processing Layer {layer}...")
                    sims = _compute_similarities(layer, questions_acts_all[layer], sv_by_layer[layer], sim_method)
                    behavior_similarities[behavior][layer] = {
                        "individual_similarities": sims["individual_similarities"],
                        "mean_cosine_similarity": sims["mean_cosine_similarity"],
                        "label": behavior.split('_')[-1],  # 'refuted' or 'supported'
                    }

            print("Done. behavior_similarities keys:", list(behavior_similarities.keys()))

            import csv

            csv_path = Path(f"/mnt/E-SSD/barcelos/steering_vectors/final_comparisons/{method}/200_instances/{model_name.replace('/','_')}/{sim_method}/train_{compared_behavior}_similarities.csv")
            csv_path.parent.mkdir(parents=True, exist_ok=True)

            row_count = 0
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["behavior", "layer", "similarity", "label"])
                for behavior, layers_data in behavior_similarities.items():
                    label = 0 if behavior.endswith("refuted") else 1
                    for layer, layer_data in layers_data.items():
                        for sim in layer_data["individual_similarities"]:
                            writer.writerow([behavior, layer, sim, label])
                            row_count += 1

            print(f"Saved {row_count} rows to {csv_path}")
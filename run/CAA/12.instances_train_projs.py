"""
Compute train+val projections for steering vectors trained on varying numbers of instances.

Uses the same first `limit` instances from train+val that were used to build each SV,
mirroring the pos[:limit] slicing in 11.instance_sv.py.

For each limit in limits (default: range(10, 200, 10)), loads SVs from
    final_steering_vectors/{limit}_instances/
and saves per-layer similarity CSVs to
    final_comparisons/CAA/{limit}_instances/

Usage:
    python 12.instances_train_projs.py config.yaml
"""
import sys
import csv
import logging
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from tqdm.auto import tqdm

from methods import load_model_and_tokenizer
from data import CAADataset
from utils import set_seed, load_config

load_dotenv()
set_seed(42)


def _load_sv(sv_path):
    sv_dict = torch.load(sv_path, map_location="cpu")
    if isinstance(sv_dict, dict) and "direction" in sv_dict:
        return sv_dict["direction"]
    elif isinstance(sv_dict, torch.Tensor):
        return sv_dict
    raise ValueError(f"Unknown format in {sv_path}")


def _compute_similarities(questions_acts, main_vector, method="projection"):
    if main_vector.dim() == 1:
        main_vector = main_vector.unsqueeze(0)
    main_vector = main_vector.to(questions_acts.device)

    if method == "cos_sim":
        similarities = F.cosine_similarity(questions_acts, main_vector, dim=-1)
    elif method == "projection":
        sv_unit = main_vector / main_vector.norm(dim=-1, keepdim=True)
        similarities = (questions_acts * sv_unit)
    else:
        raise ValueError(f"Unknown similarity method '{method}'.")

    return {"mean_cosine_similarity": similarities.mean().item(), "individual_similarities": similarities.tolist()}


def get_layer_module(model, layer_idx):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    elif (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        return model.model.language_model.layers[layer_idx]
    raise ValueError("Unsupported model architecture")


def extract_activations_all_layers(model, tokenizer, prompts, layer_indices, token_position=-2, module_name="residual"):
    layer_activations = {idx: [] for idx in layer_indices}
    handles = []

    for idx in layer_indices:
        target_layer = get_layer_module(model, idx)
        target_module = target_layer if module_name == "residual" else getattr(target_layer, module_name)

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


if __name__ == "__main__":
    config = load_config(sys.argv[1])

    models = config["models"]
    methods = config["methods"]
    compared_behaviors = config["behaviors"]
    # behaviors to project: must include both refuted and supported instances
    projection_behaviors = config.get(
        "projection_behaviors",
        ['averitec_refuted', 'averitec_supported', 'factors_refuted', 'factors_supported', 'politifact_refuted', 'politifact_supported'],
    )
    limits = config.get("limits", list(range(10, 200, 10)))
    sim_methods = config.get("sim_methods", ["projection"])
    token_position = config.get("token_position", -2)
    chat_template = config.get("chat_template", True)
    sv_base = config.get("sv_base", "final_steering_vectors")
    comparisons_base = config.get("comparisons_base", "final_comparisons")
    log_level = config.get("log_level", "INFO")
    caa_path = os.getenv("CAA_PATH")

    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=getattr(logging, log_level.upper(), logging.INFO),
    )
    logger = logging.getLogger(__name__)

    if "cuda" in config and config["cuda"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = config["cuda"]

    logger.info(f"Using CUDA devices: {os.environ.get('CUDA_VISIBLE_DEVICES', 'None')}")
    logger.info(f"Limits: {limits}")

    for model_name in models:
        torch.cuda.empty_cache()
        logger.info(f"Loading model: {model_name}")
        model, tokenizer = load_model_and_tokenizer(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

        for method in methods:
            module_name = "self_attn" if method == "ITI" else "residual"

            for limit in tqdm(limits, desc=f"{model_name.split('/')[-1]} | {method}"):
                sv_base_dir = (
                    Path(sv_base) / f"{limit}_instances" / model_name.replace("/", "_") / method
                )

                for sim_method in sim_methods:
                    for compared_behavior in compared_behaviors:
                        behavior_dir = sv_base_dir / compared_behavior / module_name
                        if not behavior_dir.exists():
                            logger.warning(f"No SVs at {behavior_dir}, skipping.")
                            continue

                        sv_by_layer = {}
                        for layer_dir in sorted(
                            behavior_dir.glob("layer_*"),
                            key=lambda p: int(p.name.split("_")[1]),
                        ):
                            sv_file = layer_dir / "sv.pt"
                            if sv_file.exists():
                                sv_by_layer[int(layer_dir.name.split("_")[1])] = _load_sv(sv_file)

                        valid_layers = sorted(sv_by_layer.keys())
                        if not valid_layers:
                            logger.warning(f"No valid SVs for {compared_behavior}, skipping.")
                            continue

                        behavior_similarities = {}
                        for behavior in projection_behaviors:
                            logger.info(f"[{limit} inst] Loading train+val for '{behavior}'...")
                            train_ds = CAADataset(
                                data_dir=caa_path, split="train", behavior=behavior, tokenizer=tokenizer
                            )
                            val_ds = CAADataset(
                                data_dir=caa_path, split="val", behavior=behavior, tokenizer=tokenizer
                            )
                            questions = (
                                train_ds.get_open_ended_prompts(apply_chat_template=chat_template)
                                + val_ds.get_open_ended_prompts(apply_chat_template=chat_template)
                            )
                            # Mirror pos[:limit] slicing from SV creation in 11.instance_sv.py
                            questions_samples = questions[:limit]

                            acts_all = extract_activations_all_layers(
                                model, tokenizer, questions_samples, valid_layers, token_position, module_name
                            )

                            behavior_similarities[behavior] = {}
                            for layer in valid_layers:
                                sims = _compute_similarities(acts_all[layer], sv_by_layer[layer], sim_method)
                                behavior_similarities[behavior][layer] = {
                                    "individual_similarities": sims["individual_similarities"],
                                    "mean_cosine_similarity": sims["mean_cosine_similarity"],
                                    "label": behavior.split("_")[-1],
                                }

                        csv_path = (
                            Path(comparisons_base)
                            / method
                            / f"{limit}_instances"
                            / model_name.replace("/", "_")
                            / sim_method
                            / f"train_{compared_behavior}_similarities.csv"
                        )
                        csv_path.parent.mkdir(parents=True, exist_ok=True)

                        row_count = 0
                        with open(csv_path, "w", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(["behavior", "layer", "similarity", "label"])
                            for behavior, layers_data in behavior_similarities.items():
                                label = 1 if behavior.endswith("refuted") else 0
                                for layer, layer_data in layers_data.items():
                                    for sim in layer_data["individual_similarities"]:
                                        writer.writerow([behavior, layer, sim, label])
                                        row_count += 1

                        logger.info(f"Saved {row_count} rows to {csv_path}")

        del model, tokenizer
        torch.cuda.empty_cache()

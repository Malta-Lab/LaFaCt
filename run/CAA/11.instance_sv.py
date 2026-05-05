"""
Generate steering vectors using both train and val splits, only for the best layer
per model/behavior (determined from comparison JSON files).

Usage:
    python 5.bigger_sv.py config.yaml

The best layer is read from:
    <comparisons_dir>/CAA/<model_dir>/projection/mlp_clf_results_<behavior>_similarities.json

Vectors are saved under "final_steering_vectors/" instead of "steering_vectors/".
"""
import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from methods import *
from dotenv import load_dotenv
from tqdm.auto import tqdm
from utils import set_seed, load_config
from data import CAADataset, MWEDataset, TruthfulQADataset
import os

load_dotenv()
set_seed(42)

FACTUAL_BEHAVIORS = {"averitec_refuted", "factors_refuted", "politifact_refuted"}


def load_dataset(dataset_name, behavior, **kwargs):
    aval_datasets = {
        "CAA": (CAADataset, os.getenv("CAA_PATH")),
        "MWE": (MWEDataset, os.getenv("MWE_PATH")),
        "TQA": (TruthfulQADataset, os.getenv("TQA_PATH")),
    }
    if dataset_name not in aval_datasets:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    dataset_class, data_dir = aval_datasets[dataset_name]
    if behavior not in dataset_class.behaviors:
        raise ValueError(f"Behavior '{behavior}' not found in dataset '{dataset_name}'.")
    return dataset_class(data_dir=data_dir, behavior=behavior, **kwargs)


def get_best_layer(comparisons_dir, model_id, behavior):
    """Read best_layer from the comparison JSON summary for a given model/behavior."""
    model_dir = model_id.replace("/", "_")
    json_path = (
        Path(comparisons_dir)
        / "CAA"
        / model_dir
        / "projection"
        / f"mlp_clf_results_{behavior}_similarities.json"
    )
    if not json_path.exists():
        return None
    with open(json_path) as f:
        data = json.load(f)
    return data.get("summary", {}).get("best_layer")


def save_final_sv(steerer, behavior, dataset_name, output_root="final_steering_vectors", experiment=None):
    """Save steering vector under output_root using the same structure as save_steering_vector."""
    beh_key = f"{behavior}_{experiment}" if experiment else behavior
    filepath = (
        Path(output_root)
        / steerer.model.config._name_or_path.replace("/", "_")
        / steerer.__class__.__name__
        / beh_key
        / steerer.module_name
        / f"layer_{steerer.layer_idx}"
        / "sv.pt"
    )
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if steerer.steering_vector is None:
        raise ValueError("Steering vector not calculated yet.")

    meta = vars(steerer).copy()
    meta["model"] = steerer.model.config._name_or_path
    meta["tokenizer"] = steerer.tokenizer.name_or_path
    meta["dataset"] = dataset_name
    del meta["handle"]
    del meta["steering_vector"]

    with open(filepath.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=4)

    torch.save(steerer.steering_vector, filepath)
    return filepath


if __name__ == "__main__":
    config = load_config(sys.argv[1])
    models = config["models"]
    methods = config["methods"]
    methods_kwargs = config.get("methods_kwargs", {})
    behaviors = config["behaviors"]
    limits = list(range(10,200, 10))
    
    chat_template = config.get("chat_template", True)
    comparisons_dir = config.get("comparisons_dir", "comparisons")
    output_root = config.get("output_root", "final_steering_vectors")
    log_level = config.get("log_level", "INFO")

    logger = logging.getLogger(__name__)
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=getattr(logging, log_level.upper(), logging.INFO),
    )

    if "cuda" in config and config["cuda"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = config["cuda"]

    logger.info(f"Using CUDA devices: {os.environ.get('CUDA_VISIBLE_DEVICES', 'None')}")
    logger.info(f"Starting final steering vector generation with config: {config}")
    for model in models:
        for limit in limits:
            output_root = f'final_steering_vectors/{str(limit)}_instances'
            model_instance, tokenizer = load_model_and_tokenizer(model)
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

            total_iterations = len(behaviors) * len(methods)
            pbar = tqdm(total=total_iterations, desc=f"Progress for {model.split('/')[-1]}", dynamic_ncols=True)

            for behavior in behaviors:
                for method in methods:
                    pbar.set_description(
                        f"Model: {model.split('/')[-1]} | Behavior: {behavior} | Method: {method}"
                    )

                    best_layer = get_best_layer(comparisons_dir, model, behavior)
                    if best_layer is None:
                        logger.warning(
                            f"No best_layer found for model='{model}' behavior='{behavior}'. Skipping."
                        )
                        pbar.update(1)
                        continue

                    logger.info(f"Best layer for {model}/{behavior}: {best_layer}")

                    # Build combined prompt pairs from train + val (for factual behaviors)
                    # or just the configured split for non-factual ones.
                    base_kwargs = {**config.get("dataset_kwargs", {})}

                    if behavior in FACTUAL_BEHAVIORS:
                        train_ds = load_dataset(
                            config["dataset"], behavior, tokenizer=tokenizer,
                            **{**base_kwargs, "split": "train"},
                        )
                        val_ds = load_dataset(
                            config["dataset"], behavior, tokenizer=tokenizer,
                            **{**base_kwargs, "split": "val"},
                        )
                        pos_train, neg_train = train_ds.get_prompt_pairs(apply_chat_template=chat_template)
                        pos_val, neg_val = val_ds.get_prompt_pairs(apply_chat_template=chat_template)
                        pos = pos_train + pos_val
                        neg = neg_train + neg_val
                    else:
                        dataset = load_dataset(
                            config["dataset"], behavior, tokenizer=tokenizer, **base_kwargs,
                        )
                        if not dataset:
                            logger.warning(f"Empty dataset for behavior '{behavior}'. Skipping.")
                            pbar.update(1)
                            continue
                        pos, neg = dataset.get_prompt_pairs(apply_chat_template=chat_template)

                    if limit:
                        pos, neg = pos[:limit], neg[:limit]

                    if method in ["CAA", "ITI", "GCAV"]:
                        steerer = METHODS[method](
                            model=model_instance,
                            tokenizer=tokenizer,
                            layer_idx=best_layer,
                            **methods_kwargs.get(method, {}),
                        )
                        steerer.calculate_steering_vector(pos, neg)
                        saved_path = save_final_sv(
                            steerer,
                            behavior=behavior,
                            dataset_name=config["dataset"],
                            output_root=output_root,
                            experiment=config.get("experiment", None),
                        )
                        logger.info(f"Saved SV to {saved_path}")
                        del steerer

                    elif method in ["BiPO"]:
                        if behavior in FACTUAL_BEHAVIORS:
                            train_ds = load_dataset(
                                config["dataset"], behavior, tokenizer=tokenizer,
                                **{**base_kwargs, "split": "train"},
                            )
                            val_ds = load_dataset(
                                config["dataset"], behavior, tokenizer=tokenizer,
                                **{**base_kwargs, "split": "val"},
                            )
                            triplets = (
                                train_ds.get_prompt_triplets(apply_chat_template=chat_template)
                                + val_ds.get_prompt_triplets(apply_chat_template=chat_template)
                            )
                        else:
                            dataset = load_dataset(
                                config["dataset"], behavior, tokenizer=tokenizer, **base_kwargs,
                            )
                            triplets = dataset.get_prompt_triplets(apply_chat_template=chat_template)

                        if limit:
                            triplets = triplets[:limit]

                        steerer = METHODS[method](
                            model=model_instance,
                            tokenizer=tokenizer,
                            layer_idx=best_layer,
                            **methods_kwargs.get(method, {}),
                        )
                        steerer.calculate_steering_vector(triplets)
                        saved_path = save_final_sv(
                            steerer,
                            behavior=behavior,
                            dataset_name=config["dataset"],
                            output_root=output_root,
                            experiment=config.get("experiment", None),
                        )
                        logger.info(f"Saved SV to {saved_path}")
                        del steerer

                    else:
                        raise ValueError(f"Unsupported method: {method}")

                    pbar.update(1)

            pbar.close()
            del model_instance, tokenizer
            torch.cuda.empty_cache()

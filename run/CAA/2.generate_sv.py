"""
Generate steering vectors for a group of models, methods and layers.

Usage:

- Set a config.yaml file with model, method and layer.

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from methods import *
from dotenv import load_dotenv
from tqdm.auto import tqdm
from utils import set_seed, load_config
from data import CAADataset, MWEDataset, TruthfulQADataset
import os
import logging 


load_dotenv()
set_seed(42)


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
        raise ValueError(
            f"Behavior '{behavior}' not found in dataset '{dataset_name}'."
        )

    return dataset_class(data_dir=data_dir, behavior=behavior, **kwargs)


if __name__ == "__main__":
    config = load_config(sys.argv[1])
    models = config["models"]
    methods = config["methods"]
    methods_kwargs = config.get("methods_kwargs", {})
    behaviors = config["behaviors"]
    limit = config.get("limit", None)
    chat_template = config.get("chat_template", True)
    fast_computation = config.get("fast_computation", False)
    semifast_computation = config.get("semifast_computation", False)
    log_level = config.get("log_level", "INFO")

    logger = logging.getLogger(__name__)
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=getattr(logging, log_level.upper(), logging.INFO),
    )

    if "cuda" in config and config["cuda"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = config["cuda"]

    logger.info(f"Using CUDA devices: {os.environ.get('CUDA_VISIBLE_DEVICES', 'None')}")

    logger.info(f"Starting steering vector generation with config: {config}")
    logger.debug(
        f"Models: {models} | Methods: {methods} | Behaviors: {behaviors} | Limit: {limit} | Log Level: {log_level}"
    )

    FACTUAL_BEHAVIORS = {
        "averitec_refuted",
        "factors_refuted",
        "politifact_refuted",
    }

    for model in models:
        model_instance, tokenizer = load_model_and_tokenizer(model)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

        if hasattr(model_instance.config, "num_hidden_layers"):
            # Llama-3.2: 1b-instruct e 3b-instruct
            # Gemma-3: 270m-it e 1b-it
            # Qwen-3.5: 0.8b, 2b, 4b, 9b -> necessario baixar transformers 5.50dev0 para acessar.
            num_layers = model_instance.config.num_hidden_layers
        elif hasattr(model_instance.config, "text_config") and hasattr(model_instance.config.text_config, "num_hidden_layers"):
            # Gemma-3: 4b-it e 12b-it
            num_layers = model_instance.config.text_config.num_hidden_layers
        else:
            num_layers = len(model_instance.model.layers)
            
        # Dynamically set layers based on the selected model
        layers = list(range(num_layers))
        
        total_iterations = len(behaviors) * len(methods) * len(layers)
        pbar = tqdm(total=total_iterations, desc=f"Progress for {model.split('/')[-1]}", dynamic_ncols=True)

        for behavior in behaviors:
            dataset_kwargs = {**config.get("dataset_kwargs", {})}
            if behavior in FACTUAL_BEHAVIORS:
                dataset_kwargs["split"] = "train"
            dataset = load_dataset(
                dataset_name=config["dataset"],
                behavior=behavior,
                tokenizer=tokenizer,
                **dataset_kwargs,
            )

            # Check if behavior exists in dataset
            if not dataset:
                logger.warning(
                    f"Behavior '{behavior}' not found in dataset '{config['dataset']}'. Skipping..."
                )
                pbar.update(len(methods) * len(layers))
                continue

            for method in methods:
                pbar.set_description(
                    f"Model: {model.split('/')[1]} | Behavior: {behavior} | Method: {method}"
                )

                if method in ["CAA", "ITI", "GCAV"]:
                    pos, neg = dataset.get_prompt_pairs(
                        apply_chat_template=chat_template
                    )
                    if limit:
                        pos, neg = pos[:limit], neg[:limit]
                        
                    if fast_computation:
                        # Single set of forward passes captures every layer at once.
                        # PARA MODELOS DE ATE 2B, C.C estoura a memoria.
                        sv_dict = METHODS[method].compute_all_layers(
                            model=model_instance,
                            tokenizer=tokenizer,
                            positive_prompts=pos,
                            negative_prompts=neg,
                            layer_indices=layers,
                            **methods_kwargs.get(method, {}),
                        )
                        for layer, sv in sv_dict.items():
                            steerer = METHODS[method](
                                model=model_instance,
                                tokenizer=tokenizer,
                                layer_idx=layer,
                                **methods_kwargs.get(method, {}),
                            )
                            steerer.steering_vector = sv
                            steerer.save_steering_vector(
                                behavior=behavior,
                                dataset=config["dataset"],
                                experiment=config.get("experiment", None),
                            )
                            del steerer
                            pbar.update(1)
                        del sv_dict
                    elif semifast_computation:
                        # Split layers into two roughly equal chunks
                        mid = len(layers) // 2
                        layer_chunks = [layers[:mid], layers[mid:]]

                        for chunk in layer_chunks:
                            sv_dict = METHODS[method].compute_all_layers(
                                model=model_instance,
                                tokenizer=tokenizer,
                                positive_prompts=pos,
                                negative_prompts=neg,
                                layer_indices=chunk,
                                **methods_kwargs.get(method, {}),
                            )

                            for layer, sv in sv_dict.items():
                                steerer = METHODS[method](
                                    model=model_instance,
                                    tokenizer=tokenizer,
                                    layer_idx=layer,
                                    **methods_kwargs.get(method, {}),
                                )
                                steerer.steering_vector = sv
                                steerer.save_steering_vector(
                                    behavior=behavior,
                                    dataset=config["dataset"],
                                    experiment=config.get("experiment", None),
                                )
                                del steerer
                                pbar.update(1)
                            del sv_dict

                    else:
                        for layer in layers:
                            steerer = METHODS[method](
                                model=model_instance,
                                tokenizer=tokenizer,
                                layer_idx=layer,
                                **methods_kwargs.get(method, {}),
                            )
                            logger.debug(steerer)
                            steerer.calculate_steering_vector(pos, neg)
                            steerer.save_steering_vector(
                                behavior=behavior,
                                dataset=config["dataset"],
                                experiment=config.get("experiment", None),
                            )
                            del steerer
                            pbar.update(1)

                elif method in ["VectorOptimization"]:
                    raise NotImplementedError(
                        "VectorOptimization method not implemented in this script yet."
                    )

                elif method in ["BiPO"]:
                    triplets = dataset.get_prompt_triplets(
                        apply_chat_template=chat_template
                    )
                    if limit:
                        triplets = triplets[:limit]

                    for layer in layers:
                        steerer = METHODS[method](
                            model=model_instance,
                            tokenizer=tokenizer,
                            layer_idx=layer,
                            **methods_kwargs.get(method, {}),
                        )
                        logger.debug(steerer)
                        steerer.calculate_steering_vector(triplets)
                        steerer.save_steering_vector(
                            behavior=behavior,
                            dataset=config["dataset"],
                            experiment=config.get("experiment", None),
                        )
                        del steerer
                        pbar.update(1)

                else:
                    raise ValueError(f"Unsupported method: {method}")

        pbar.close()
        del model_instance, tokenizer
        torch.cuda.empty_cache()

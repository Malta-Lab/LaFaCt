from abc import ABC, abstractmethod
import inspect
from pathlib import Path
import torch
torch.cuda.empty_cache()
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import os


class SteeringVectorMethod(ABC):
    def __init__(self, model, tokenizer, layer_idx: int, module_name: str):
        self.model = model
        self.tokenizer = tokenizer
        self.layer_idx = layer_idx
        self.module_name = module_name
        self.steering_vector = None
        self.handle = None

    def _get_target_module(self):
        """Identifies the layer based on model architecture (Llama vs GPT)."""
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            # Llama-3.2: 1b-instruct e 3b-instruct
            # Gemma-3: 270m-it e 1b-it
            # Qwen-3.5: 0.8b, 2b, 4b, 9b -> necessario baixar transformers 5.50dev0 para acessar.
            target_layer = self.model.model.layers[self.layer_idx]
        elif hasattr(self.model, "model") and hasattr(self.model.model, "language_model") and hasattr(self.model.model.language_model, "layers") :
            # Gemma-3: 4b-it e 12b-it
            target_layer = self.model.model.language_model.layers[self.layer_idx]
        elif hasattr(self.model, "transformer") and hasattr(
            self.model.transformer, "h"
        ):
            target_layer = self.model.transformer.h[self.layer_idx]
        else:
            raise ValueError("Unsupported model architecture")

        if self.module_name == "residual":
            return target_layer
        return getattr(target_layer, self.module_name)

    @abstractmethod
    def calculate_steering_vector(self):
        """Calculates the steering vector based on the method's logic."""
        pass

    @abstractmethod
    def apply_steering(self, coeff=1.0, prompt_len=0):
        """Applies the steering vector during model inference."""
        pass

    @abstractmethod
    def remove_steering(self):
        """Removes the steering hook to restore original model behavior."""
        pass

    def forward(self, coeff: float = 1.0, use_prompt_len: int | bool = False, **kwargs):
        """
        Basic forward method that applies steering, runs the model, and then removes steering hook.

        :param coeff: Steering coefficient to control the strength of the steering vector.
        :param use_prompt_len: If True, uses the length of the input prompt to determine how many initial tokens to apply steering to. If an integer is provided, it directly specifies the prompt length.
        :param kwargs: Additional keyword arguments passed to the model's forward method.

        Returns:
            The output from the model's forward pass after applying steering.
        """
        if isinstance(use_prompt_len, int):
            prompt_len = use_prompt_len
        else:
            if use_prompt_len:
                prompt_len = kwargs.get("input_ids").shape[1]
            else:
                prompt_len = 0
        self.apply_steering(coeff=coeff, prompt_len=prompt_len)
        outputs = self.model(**kwargs)
        self.remove_steering()
        return outputs

    def __call__(
        self, coeff: float = 1.0, use_prompt_len: int | bool = False, **kwargs
    ):
        """
        Allows the instance to be called directly, which will apply steering, run the model, and then remove steering hook.

        :param coeff: Steering coefficient to control the strength of the steering vector.
        :param use_prompt_len: If True, uses the length of the input prompt to determine how many initial tokens to apply steering to. If an integer is provided, it directly specifies the prompt length.
        :param kwargs: Additional keyword arguments passed to the model's forward method.

        """
        return self.forward(coeff=coeff, use_prompt_len=use_prompt_len, **kwargs)

    def generate(
        self, coeff: float = 1.0, use_prompt_len: int | bool = False, **generate_kwargs
    ):
        if isinstance(use_prompt_len, int):
            prompt_len = use_prompt_len
        else:
            if use_prompt_len and "input_ids" in generate_kwargs:
                prompt_len = generate_kwargs.get("input_ids").shape[1]
            else:
                prompt_len = 0
        self.apply_steering(coeff=coeff, prompt_len=prompt_len)
        outputs = self.model.generate(**generate_kwargs)
        self.remove_steering()
        return outputs

    def save_steering_vector(self, behavior, **kwargs):
        """Saves the steering vector to a file and its metadata."""
        if "experiment" in kwargs and kwargs["experiment"]:
            behavior = f"{behavior}_{kwargs['experiment']}"

        filepath = (
            Path("steering_vectors")
            / self.model.config._name_or_path.replace("/", "_")
            / self.__class__.__name__
            / behavior
            / self.module_name
            / f"layer_{self.layer_idx}"
            / "sv.pt"
        )
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if self.steering_vector is None:
            raise ValueError("Steering vector not calculated yet.")

        with open(f"{filepath}".replace(".pt", ".json"), "w") as f:
            meta = vars(self).copy()
            meta["model"] = self.model.config._name_or_path
            meta["tokenizer"] = self.tokenizer.name_or_path
            del meta["handle"]
            del meta["steering_vector"]
            meta.update(kwargs)
            json.dump(meta, f, indent=4)

        torch.save(self.steering_vector, filepath)

    def load_steering_vector(self, filepath):
        """Loads the steering vector from a file."""
        self.steering_vector = torch.load(filepath)

    @classmethod
    def compute_all_layers(
        cls,
        model,
        tokenizer,
        positive_prompts,
        negative_prompts,
        layer_indices,
        **kwargs,
    ):
        """
        Computes steering vectors for every layer index in a single sweep.

        Default implementation delegates to ``calculate_steering_vector`` once
        per layer.  Subclasses should override this with a hook-based approach
        that registers handles on all layers before the first forward pass so
        that a single pass captures every layer's activations simultaneously,
        reducing forward passes from O(layers × pairs) to O(pairs).

        Returns:
            dict[int, torch.Tensor]: mapping layer_idx → steering_vector.
        """
        result = {}
        for idx in layer_indices:
            instance = cls(model=model, tokenizer=tokenizer, layer_idx=idx, **kwargs)
            instance.calculate_steering_vector(positive_prompts, negative_prompts)
            result[idx] = instance.steering_vector
            print(idx)
        return result

    @classmethod
    def from_pretrained(cls, filepath, model=None, tokenizer=None):
        """
        Loads a steering vector, automatically filtering out JSON metadata
        that is not part of the class constructor.
        Usage:
        steerer = CAA.from_pretrained("/path/to/sv.pt", model=model, tokenizer=tokenizer)
        or
        steerer = CAA.from_pretrained("/path/to/sv.pt")

        """
        pt_path = Path(filepath)
        json_path = pt_path.with_suffix(".json")

        if not json_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {json_path}")

        if not pt_path.exists():
            raise FileNotFoundError(f"Steering vector file not found: {pt_path}")

        # 1. Load Metadata
        with open(json_path, "r") as f:
            config = json.load(f)

        if model is None or tokenizer is None:
            model_name = config.get("model")
            if not model_name:
                raise ValueError(
                    "Model name not found in JSON and no model object provided."
                )

            print(f"Loading model and tokenizer: {model_name}...")
            loaded_model, loaded_tokenizer = load_model_and_tokenizer(model_name)

            if model is None:
                model = loaded_model
            if tokenizer is None:
                tokenizer = loaded_tokenizer

        signature_params = inspect.signature(cls.__init__).parameters

        filtered_kwargs = {
            k: v
            for k, v in config.items()
            if k in signature_params and k not in ["self", "model", "tokenizer"]
        }

        instance = cls(model=model, tokenizer=tokenizer, **filtered_kwargs)
        instance.load_steering_vector(pt_path)

        return instance


def load_model_and_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, cache_dir=os.getenv("HF_CACHE_DIR")
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, cache_dir=os.getenv("HF_CACHE_DIR"),
    ).to("cuda")
    return model, tokenizer

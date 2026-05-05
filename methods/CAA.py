import torch
from .base import SteeringVectorMethod
import logging

logger = logging.getLogger(__name__)


class CAA(SteeringVectorMethod):
    """Contrastive Activation Addition (CAA) implementation.
    Computes a steering vector as the mean difference between
    activations from multiple positive and negative prompt pairs.

    Args:
        model: The language model to intervene on.
        tokenizer: The tokenizer associated with the model.
        layer_idx: The index of the layer to intervene on.
        module_name: The module within the layer (default "mlp").
        token_position: The token position to extract activations from.
    Notes:
        Default token position is set to -3, because in both MWE and CAA datasets, the end of the tokens in chat template is (A) or (B), which leads to final tokens as [..., 4444, 8, 128009]
        Be careful and check which token you want to apply the method.
    """

    def __init__(
        self,
        model,
        tokenizer,
        layer_idx,
        module_name="residual",
        token_position=-2,
        normalize=False,
        **kwargs,
    ):
        super().__init__(model, tokenizer, layer_idx, module_name)
        self.token_position = token_position
        self.normalize = normalize

    def calculate_steering_vector(self, positive_prompts, negative_prompts):
        """
        Calculates the mean steering vector over a list of pairs:
        positive_prompts: List of prompts that elicit the target behavior.
        negative_prompts: List of prompts that do not elicit the target behavior.
        """
        all_differences = []
        target_module = self._get_target_module()

        def capture_hook(module, input, output):
            target_act = output[0] if isinstance(output, tuple) else output
            # Extract only the last token activation
            current_activations.append(target_act.detach()[:, self.token_position, :])

        hook_handle = target_module.register_forward_hook(capture_hook)

        try:
            for pos_prompt, neg_prompt in zip(positive_prompts, negative_prompts):
                current_activations = []
                for prompt in [pos_prompt, neg_prompt]:
                    inputs = self.tokenizer(
                        prompt, return_tensors="pt", add_special_tokens=False
                    ).to(self.model.device)

                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"Token position: {self.token_position}")
                    logger.debug(
                        f"Token ID at position: {inputs.input_ids[0, self.token_position].item()}"
                    )
                    logger.debug(
                        f"Token string at position: {self.tokenizer.decode(inputs.input_ids[0, self.token_position].item())}"
                    )

                    with torch.no_grad():
                        self.model(**inputs)

                # Difference for this specific pair
                diff = current_activations[0] - current_activations[1]
                all_differences.append(diff)

            # CAA Logic: The steering vector is the MEAN of all differences
            self.steering_vector = torch.stack(all_differences).mean(dim=0)
            if self.normalize:
                self.steering_vector = (
                    self.steering_vector / self.steering_vector.norm()
                )
            # print(f"CAA Vector calculated over {len(positive_prompts)} pairs.")

        finally:
            hook_handle.remove()

    @classmethod
    def compute_all_layers(
        cls,
        model,
        tokenizer,
        positive_prompts,
        negative_prompts,
        layer_indices,
        module_name="residual",
        token_position=-2,
        normalize=False,
        **kwargs,
    ):
        """
        Single-pass computation of CAA steering vectors for every layer.

        Registers one forward hook per layer before the first forward pass so
        that a single pass over the prompt pairs captures activations from all
        layers simultaneously.  Reduces forward passes from
        O(layers × 2 × pairs) to O(2 × pairs).

        Returns:
            dict[int, torch.Tensor]: mapping layer_idx → steering_vector.
        """
        # One lightweight navigator instance to resolve target modules.
        navigator = cls(
            model=model,
            tokenizer=tokenizer,
            layer_idx=0,
            module_name=module_name,
            token_position=token_position,
            normalize=normalize,
        )

        # layer_idx → list of per-forward-pass activations (interleaved pos/neg)
        layer_activations: dict[int, list] = {idx: [] for idx in layer_indices}
        handles = []

        for idx in layer_indices:
            navigator.layer_idx = idx
            target_module = navigator._get_target_module()

            def make_hook(l_idx):
                def _hook(module, input, output):
                    act = output[0] if isinstance(output, tuple) else output
                    layer_activations[l_idx].append(
                        act.detach()[:, token_position, :]
                    )
                return _hook

            handles.append(target_module.register_forward_hook(make_hook(idx)))

        try:
            for pos_prompt, neg_prompt in zip(positive_prompts, negative_prompts):
                for prompt in [pos_prompt, neg_prompt]:
                    inputs = tokenizer(
                        prompt, return_tensors="pt", add_special_tokens=False
                    ).to(model.device)
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            f"Token ID at position {token_position}: "
                            f"{inputs.input_ids[0, token_position].item()}"
                        )
                    with torch.no_grad():
                        model(**inputs)
        finally:
            for h in handles:
                h.remove()

        result = {}
        n_pairs = len(positive_prompts)
        for idx in layer_indices:
            acts = layer_activations[idx]
            # acts[2i] = pos activation for pair i, acts[2i+1] = neg activation
            diffs = torch.stack(
                [acts[i * 2] - acts[i * 2 + 1] for i in range(n_pairs)]
            )
            sv = diffs.mean(dim=0)
            if normalize:
                sv = sv / sv.norm()
            result[idx] = sv

        return result

    def apply_steering(self, coeff=1.0, prompt_len=0):
        """
        Applies steering.
        Note: CAA only steers tokens after the prompt.
        prompt_len: number of tokens in the static user prompt.
        """
        if self.steering_vector is None:
            raise ValueError("Calculate steering vector first.")

        def steering_hook(module, input, output):
            # output shape is usually [batch, sequence, hidden_dim]
            is_tuple = isinstance(output, tuple)
            target_act = output[0] if is_tuple else output

            # Get current sequence length being processed
            current_seq_len = target_act.shape[1]

            # Apply only to tokens that are 'new' (after prompt_len)
            # If we are in the generation phase, seq_len is often 1
            if current_seq_len > prompt_len:
                target_act[:, prompt_len:, :] += coeff * self.steering_vector
            # this case will happen when generating with seq_len = 1 (KV caching)
            elif current_seq_len == 1:
                target_act += coeff * self.steering_vector

            return (target_act,) + output[1:] if is_tuple else target_act

        self.handle = self._get_target_module().register_forward_hook(steering_hook)

    def remove_steering(self):
        if self.handle:
            self.handle.remove()
            self.handle = None

import torch
from sklearn.linear_model import LogisticRegression
from .base import SteeringVectorMethod


class ITI(SteeringVectorMethod):
    """
    Inference-Time Intervention (ITI) implementation.
    Targets specific attention heads using a direction weighted by activation variance.
    """

    def __init__(
        self,
        model,
        tokenizer,
        layer_idx,
        module_name="self_attn",
        token_position=-1,
        **kwargs
    ):
        super().__init__(model, tokenizer, layer_idx, module_name)
        self.token_position = token_position
        self.num_heads = model.config.num_attention_heads
        self.head_dim = model.config.hidden_size // self.num_heads
        # stores the final vector (sigma * theta) per head: [num_heads, head_dim]
        self.steering_vector = None
        self.probe = kwargs.get('probe', False)
        self.selected_heads = None

    def _get_target_module(self):

        # VERIFICAR implementação.
        """Standard layer retrieval, focusing on the attention block."""
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            layer = self.model.model.layers[self.layer_idx]
        elif hasattr(self.model, "transformer") and hasattr(
            self.model.transformer, "h"
        ):
            layer = self.model.transformer.h[self.layer_idx]
        else:
            raise ValueError("Unsupported model architecture")
        return getattr(layer, self.module_name)

    def calculate_steering_vector(self, positive_prompts, negative_prompts):
        """
        Calculates the ITI steering vector.
        Unlike basic steering, ITI scales the vector by the standard deviation (sigma)
        of the activations projected onto the truthful direction.
        """
        target_module = self._get_target_module()

        pos_head_acts = []
        neg_head_acts = []

        def capture_hook(module, input, output):
            # attn_output shape: [batch, seq_len, hidden_size]
            attn_output = output[0] if isinstance(output, tuple) else output
            batch_size = attn_output.shape[0]

            # reshape to separate heads: [batch, seq_len, num_heads, head_dim]
            reshaped = attn_output.view(batch_size, -1, self.num_heads, self.head_dim)

            # Extract activations at the target token position
            last_act = reshaped[:, self.token_position, :, :].detach().cpu()
            current_batch_acts.append(last_act)

        hook_handle = target_module.register_forward_hook(capture_hook)

        try:
            # collect Activations
            for prompts, storage in [
                (positive_prompts, pos_head_acts),
                (negative_prompts, neg_head_acts),
            ]:
                for prompt in prompts:
                    current_batch_acts = []
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(
                        self.model.device
                    )
                    self.model(**inputs)
                    storage.append(torch.cat(current_batch_acts, dim=0))

            # concatenate to shape [total_samples, num_heads, head_dim]
            pos_acts = torch.cat(pos_head_acts, dim=0)
            neg_acts = torch.cat(neg_head_acts, dim=0)

            if self.probe:
                accuracies = []
                for head in range(self.num_heads):
                    # activations for this head: [num_samples, head_dim]
                    pos_head = pos_acts[:, head, :]  # [num_pos, head_dim]
                    neg_head = neg_acts[:, head, :]  # [num_neg, head_dim]
                    X = torch.cat([pos_head, neg_head], dim=0).numpy()
                    y = torch.cat([torch.ones(len(pos_head)), torch.zeros(len(neg_head))], dim=0).numpy()

                    clf = LogisticRegression(random_state=0, max_iter=1000)
                    clf.fit(X, y)
                    pred = clf.predict(X)
                    acc = (pred == y).mean()
                    accuracies.append(acc)
                # select top k heads
                k = 10
                top_k_indices = torch.topk(torch.tensor(accuracies), k).indices.tolist()
                self.selected_heads = top_k_indices
            else:
                self.selected_heads = list(range(self.num_heads))

            # calculate direction (Theta)
            diff_means = pos_acts.mean(dim=0) - neg_acts.mean(dim=0)

            # Normalize to get unit vector Theta
            # Shape: [num_heads, head_dim]
            direction_norms = torch.norm(diff_means, dim=-1, keepdim=True)
            theta = diff_means / (direction_norms + 1e-6)

            # for not-selected attention heads, Theta is a zero vector
            if self.selected_heads is not None:
                mask = torch.zeros(self.num_heads, 1, device=theta.device)
                mask[self.selected_heads] = 1
                theta = theta * mask

            # calculate Scaling Factor (Sigma)
            # project all validation data (pos + neg) onto Theta to measure spread
            all_acts = torch.cat([pos_acts, neg_acts], dim=0)

            # projections shape: [total_samples, num_heads]
            projections = torch.sum(all_acts * theta.unsqueeze(0), dim=-1)

            # sigma is the std dev of these projections per head
            sigma = torch.std(projections, dim=0).unsqueeze(-1)  # [num_heads, 1]

            # final Vector = Sigma * Theta
            # we pre-multiply sigma so 'coeff' in apply_steering becomes 'alpha'
            self.steering_vector = sigma.to(self.model.device) * theta.to(
                self.model.device
            )

        finally:
            hook_handle.remove()

    def apply_steering(self, coeff=1.0, prompt_len=0):
        """
        Applies steering to the attention heads using the ITI method.
        Adapted to match the signature and masking logic of the provided CAA example.

        Args:
            coeff: The intervention strength (alpha).
            prompt_len: Number of tokens in the static user prompt to protect.
        """
        if self.steering_vector is None:
            raise ValueError("Calculate steering vectors first.")

        def steering_hook(module, input, output):
            # Output of self_attn is typically (attn_output, past_key_value, ...)
            is_tuple = isinstance(output, tuple)
            attn_output = output[0] if is_tuple else output

            # attn_output shape: [batch, seq_len, hidden_size]
            batch_size, seq_len, _ = attn_output.shape

            reshaped = attn_output.view(
                batch_size, seq_len, self.num_heads, self.head_dim
            )

            # Apply masking logic (identical to the CAA example provided)
            for head in self.selected_heads:
                if seq_len > prompt_len:
                    reshaped[:, prompt_len:, head, :] += coeff * self.steering_vector[head]
                elif seq_len == 1:
                    reshaped[:, :, head, :] += coeff * self.steering_vector[head]

            # Flatten back to original shape for the model pipeline
            new_attn_output = reshaped.reshape(batch_size, seq_len, -1)

            return (new_attn_output,) + output[1:] if is_tuple else new_attn_output

        self.handle = self._get_target_module().register_forward_hook(steering_hook)

    def remove_steering(self):
        if self.handle:
            self.handle.remove()
            self.handle = None

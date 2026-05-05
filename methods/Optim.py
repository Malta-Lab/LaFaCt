# TODO: review and test implementation

import torch
import torch.nn as nn
import torch.optim as optim
from .base import SteeringVectorMethod


class VectorOptimization(SteeringVectorMethod):
    """
    Implementation of Latent Steering Vectors (Subramani et al., 2022).
    Optimizes a vector 'v' to maximize the likelihood of a target sequence
    when 'v' is added to the activations of a prefix/null prompt.

    Nota: ainda preciso adicionar a parte referente a matriz W que eles mencionam semi-ortogonal
    Essa matriz serve para que o steering vector tenha qualquer tamanho diferente do tamanho do hidden state do modelo.
    Por enquanto, vou assumir que o steering vector tem o mesmo tamanho do hidden state.

    Nota 2: Podemos estender a ideia para otimizar em cima de múltiplas questões. Aqui começa a se parecer
    demais com simplesmente treinar o modelo, mas fica ai para finalidades de exploração e discussão.

    Nota 3: Comparar com o paper de https://github.com/DLR-SC/style-vectors-for-steering-llms
    Aqui eles usam a mesma técnica do paper de Subramani et al.

    """

    def __init__(
        self,
        model,
        tokenizer,
        layer_idx,
        module_name="residual",
        **kwargs,
    ):
        super().__init__(model, tokenizer, layer_idx, module_name)

    def calculate_steering_vector(
        self,
        target_text: str,
        prefix_text: str = "",
        lr: float = 1e-1,
        iterations: int = 100,
        show_progress: bool = True,
    ):
        """
        Optimizes a vector to steer the model towards generating target_text.

        Args:
            target_text: The string we want the model to be 'steered' towards.
            prefix_text: The initial context (often empty) where the vector is added.
            lr: Learning rate for the optimization.
            iterations: Number of optimization steps.
        """
        device = self.model.device
        target_module = self._get_target_module()

        # Tokenize target and prefix
        target_tokens = self.tokenizer(target_text, return_tensors="pt").to(device)
        prefix_tokens = self.tokenizer(prefix_text, return_tensors="pt").to(device)

        target_ids = target_tokens["input_ids"]
        # We want to calculate loss on the target tokens
        labels = target_ids.clone()

        # Initialize the steering vector as zeros or small random noise
        # Shape: [hidden_dimension]
        hidden_size = self.model.config.hidden_size
        self.steering_vector = nn.Parameter(
            torch.zeros(hidden_size, device=device, dtype=torch.bfloat16)
        )

        optimizer = optim.Adam([self.steering_vector], lr=lr)

        def optimization_hook(module, input, output):
            is_tuple = isinstance(output, tuple)
            target_act = output[0] if is_tuple else output

            # Add the steering vector to all token positions in the current forward pass
            # target_act shape: [batch, seq_len, hidden_dim]
            steered_act = target_act + self.steering_vector

            return (steered_act,) + output[1:] if is_tuple else steered_act

        # Register hook for optimization
        handle = target_module.register_forward_hook(optimization_hook)

        self.model.train()  # Ensure we can compute gradients

        for i in range(iterations):
            optimizer.zero_grad()

            # Forward pass with the steering vector being added via hook
            outputs = self.model(input_ids=target_ids, labels=labels)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            if show_progress and i % 10 == 0:
                print(f"Iteration {i}: Loss = {loss.item():.4f}")

        handle.remove()
        self.steering_vector = self.steering_vector.detach()
        self.model.eval()
        print("Latent Steering Vector optimization complete.")

    def apply_steering(self, coeff=1.0, prompt_len=0):
        """Applies the optimized vector during inference."""
        if self.steering_vector is None:
            raise ValueError("Steering vector not optimized yet.")

        def steering_hook(module, input, output):
            is_tuple = isinstance(output, tuple)
            target_act = output[0] if is_tuple else output

            # Add optimized vector scaled by coeff
            target_act = target_act + (coeff * self.steering_vector)

            return (target_act,) + output[1:] if is_tuple else target_act

        self.handle = self._get_target_module().register_forward_hook(steering_hook)

    def remove_steering(self):
        if self.handle:
            self.handle.remove()
            self.handle = None

    def generate(self, coeff=1.0, **generate_kwargs):
        self.apply_steering(coeff=coeff)
        outputs = self.model.generate(**generate_kwargs)
        self.remove_steering()
        return outputs

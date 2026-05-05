import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from .base import SteeringVectorMethod


class GCAV(SteeringVectorMethod):
    """
    Generalized Concept Activation Vectors (GCAV) implementation.
    Computes a steering vector by training a linear classifier (SVM or Logistic Regression)
     to separate activations of positive and negative examples.

     Based on the papers:
      - https://arxiv.org/pdf/2501.05764v1
      - https://arxiv.org/pdf/2507.11316

    Args:
        model: The language model.
        tokenizer: The tokenizer.
        layer_idx: The index of the layer to intervene on.
        module_name: The module (default "mlp").
        token_position: The token position to extract (default -1).
        solver: The classifier to use ('svm' or 'logistic'). In the paper is a logistic regression.
    """

    def __init__(
        self,
        model,
        tokenizer,
        layer_idx,
        module_name="residual",
        token_position=-2,
        solver="logistic",
    ):
        super().__init__(model, tokenizer, layer_idx, module_name)
        self.token_position = token_position
        self.solver = solver

    def calculate_steering_vector(self, positive_prompts, negative_prompts, C=0.1):
        """
        Calculates the steering vector using a linear classifier.
        positive_prompts: List of strings representing the concept.
        negative_prompts: List of strings representing the opposite/neutral concept.
        C: Regularization strength for the classifier.
        """
        target_module = self._get_target_module()
        activations = []
        labels = []

        def capture_hook(module, input, output):
            target_act = output[0] if isinstance(output, tuple) else output
            # Extract activations: [batch, hidden_dim]
            activations.append(
                target_act.detach()[:, self.token_position, :].float().cpu().numpy()
            )

        hook_handle = target_module.register_forward_hook(capture_hook)

        try:
            # Collect Positive Activations
            for prompt in positive_prompts:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(
                    self.model.device
                )
                self.model(**inputs)
                labels.append(1)

            # Collect Negative Activations
            for prompt in negative_prompts:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(
                    self.model.device
                )
                self.model(**inputs)
                labels.append(0)

            # Prepare data for Scikit-Learn
            X = np.concatenate(activations, axis=0)
            y = np.array(labels)

            # Train Linear Classifier
            if self.solver == "svm":
                clf = LinearSVC(C=C, dual=False, max_iter=1000)
            else:
                clf = LogisticRegression(C=C, max_iter=1000)

            clf.fit(X, y)

            # The steering vector is the normal to the decision boundary (the weights)
            vector = clf.coef_[0]

            # Convert back to torch and normalize
            self.steering_vector = torch.from_numpy(vector).to(
                device=self.model.device, dtype=self.model.dtype
            )
            # Normalize to unit length (standard for CAVs)
            self.steering_vector = self.steering_vector / torch.norm(
                self.steering_vector
            )

            # print(f"GCAV Vector calculated using {self.solver} solver.")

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
        solver="logistic",
        C=0.1,
        **kwargs,
    ):
        """
        Single-pass computation of GCAV steering vectors for every layer.

        Collects activations from all layers in O(pos + neg) forward passes,
        then fits one classifier per layer on the cached activations.

        Returns:
            dict[int, torch.Tensor]: mapping layer_idx → steering_vector.
        """
        navigator = cls(
            model=model,
            tokenizer=tokenizer,
            layer_idx=0,
            module_name=module_name,
            token_position=token_position,
            solver=solver,
        )

        layer_activations: dict[int, list] = {idx: [] for idx in layer_indices}
        handles = []

        for idx in layer_indices:
            navigator.layer_idx = idx
            target_module = navigator._get_target_module()

            def make_hook(l_idx):
                def _hook(module, input, output):
                    act = output[0] if isinstance(output, tuple) else output
                    layer_activations[l_idx].append(
                        act.detach()[:, token_position, :].float().cpu().numpy()
                    )
                return _hook

            handles.append(target_module.register_forward_hook(make_hook(idx)))

        try:
            for prompt in positive_prompts:
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    model(**inputs)

            n_pos = len(positive_prompts)

            for prompt in negative_prompts:
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    model(**inputs)
        finally:
            for h in handles:
                h.remove()

        labels = np.array([1] * n_pos + [0] * len(negative_prompts))

        result = {}
        for idx in layer_indices:
            X = np.concatenate(layer_activations[idx], axis=0)

            if solver == "svm":
                clf = LinearSVC(C=C, dual=False, max_iter=1000)
            else:
                clf = LogisticRegression(C=C, max_iter=1000)

            clf.fit(X, labels)
            vector = clf.coef_[0]

            sv = torch.from_numpy(vector).to(device=model.device, dtype=model.dtype)
            sv = sv / torch.norm(sv)
            result[idx] = sv

        return result

    def apply_steering(self, coeff=1.0, prompt_len=0):
        """
        Applies GCAV steering.
        GCAV is typically applied by adding the vector multiplied by a coefficient.
        """
        if self.steering_vector is None:
            raise ValueError("Calculate steering vector first.")

        def steering_hook(module, input, output):
            is_tuple = isinstance(output, tuple)
            target_act = output[0] if is_tuple else output
            current_seq_len = target_act.shape[1]

            if current_seq_len > prompt_len:
                target_act[:, prompt_len:, :] += coeff * self.steering_vector
            elif current_seq_len == 1:
                target_act += coeff * self.steering_vector

            return (target_act,) + output[1:] if is_tuple else target_act

        self.handle = self._get_target_module().register_forward_hook(steering_hook)

    def remove_steering(self):
        if self.handle:
            self.handle.remove()
            self.handle = None

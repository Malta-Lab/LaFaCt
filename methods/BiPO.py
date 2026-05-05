import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from methods.base import SteeringVectorMethod


class BiPO(SteeringVectorMethod):
    """
    Bi-directional Preference Optimization (BiPO) implementation.
    Optimizes a steering vector to maximize the likelihood difference between
    target and opposite behaviors relative to the original model.

    Paper: https://arxiv.org/abs/2406.00045

    Args:
        model: The language model to intervene on.
        tokenizer: The tokenizer associated with the model.
        layer_idx: The index of the layer to intervene on.
        module_name: The module within the layer (default "mlp").
        lr: Learning rate for the optimizer (default 5e-4).
        beta: The beta parameter controlling deviation (default 0.1).
        batch_size: Batch size for optimization (default 4).
        epochs: Number of training epochs (default 5).
        weight_decay: Weight decay for the optimizer (default 0.05).
        cosine_scheduler: Whether to use a cosine learning rate scheduler (default True, following the original BiPO implementation).
    """

    def __init__(
        self,
        model,
        tokenizer,
        layer_idx,
        module_name="residual",
        lr=5e-4,
        beta=0.1,
        batch_size=4,
        epochs=5,
        weight_decay=0.05,
        cosine_scheduler=True,
        **kwargs,
    ):
        super().__init__(model, tokenizer, layer_idx, module_name)
        self.lr = lr
        self.beta = beta
        self.batch_size = batch_size
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.cosine_scheduler = cosine_scheduler
        self.current_direction = 0  # Used to toggle direction during training

    def calculate_steering_vector(self, dataset):
        """
        Optimizes the steering vector using the BiPO objective.

        Args:
            dataset: A list of triplets (question, target_response, opposite_response).
        """
        hidden_size = self.model.config.hidden_size
        self.steering_vector = nn.Parameter(
            torch.zeros(hidden_size, dtype=self.model.dtype, device=self.model.device),
            requires_grad=True,
        )

        optimizer = AdamW(
            [self.steering_vector], lr=self.lr, weight_decay=self.weight_decay
        )

        if self.cosine_scheduler:
            total_steps = max((len(dataset) // self.batch_size) * self.epochs, 1)
            scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

        target_module = self._get_target_module()

        def training_hook(module, input, output):
            hidden_states = output[0] if isinstance(output, tuple) else output

            # Apply perturbation: direction * vector
            # The paper adds v to every token's activation (broadcast addition)
            # In this case, if current direction is 0, no perturbation is applied
            # and thus we get the baseline behavior.

            if self.current_direction != 0:
                perturbation = self.current_direction * self.steering_vector
                hidden_states = hidden_states + perturbation

            return (
                (hidden_states,) + output[1:]
                if isinstance(output, tuple)
                else hidden_states
            )

        hook_handle = target_module.register_forward_hook(training_hook)

        original_requires_grad = {}
        for name, param in self.model.named_parameters():
            original_requires_grad[name] = param.requires_grad
            param.requires_grad = False

        # self.model.train()
        self.model.eval()

        try:
            for _ in range(self.epochs):
                import random

                random.shuffle(dataset)

                for i in range(0, len(dataset), self.batch_size):
                    batch = dataset[i : i + self.batch_size]

                    questions = [x[0] for x in batch]
                    targets = [x[1] for x in batch]
                    opposites = [x[2] for x in batch]

                    # sample direction d ~ U{-1, 1}
                    d = 1 if torch.rand(1).item() > 0.5 else -1

                    # compute Baseline Log Probs
                    self.current_direction = 0
                    with torch.no_grad():
                        log_p_target_base = self._compute_batch_log_probs(
                            questions, targets
                        )
                        log_p_opposite_base = self._compute_batch_log_probs(
                            questions, opposites
                        )

                    # compute Steered Log Probs
                    self.current_direction = d
                    log_p_target_steered = self._compute_batch_log_probs(
                        questions, targets
                    )
                    log_p_opposite_steered = self._compute_batch_log_probs(
                        questions, opposites
                    )

                    # loss: -log(sigmoid( d * beta * (diff_T - diff_O) ))
                    # where diff_X = log_p_X_steered - log_p_X_base

                    diff_target = log_p_target_steered - log_p_target_base
                    diff_opposite = log_p_opposite_steered - log_p_opposite_base

                    logits = d * self.beta * (diff_target - diff_opposite)
                    loss = -F.logsigmoid(logits).mean()

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    if self.cosine_scheduler:
                        scheduler.step()

            # print(f"BiPO Vector optimized over {self.epochs} epochs.")

        finally:
            hook_handle.remove()

            for name, param in self.model.named_parameters():
                param.requires_grad = original_requires_grad[name]

            self.steering_vector = self.steering_vector.detach()

    def _compute_batch_log_probs(self, questions, responses):
        # Tokenize full prompts
        # prompts = [q + r for q, r in zip(questions, responses)]
        prompts = responses

        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).to(self.model.device)

        # Get Logits
        logits = self.model(**inputs).logits

        # Shift for Causal LM
        # logits[t] predicts input_ids[t+1]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = inputs.input_ids[..., 1:].contiguous()

        # Create Mask for Questions (Vectorized)
        # Get Q lengths efficiently. Note: We subtract 1 because of the shift.
        # We want to ignore the loss for tokens that belong to the Question.
        # The last token of the Question PREDICTS the first token of the Response, so we keep that index.
        q_lens = [len(self.tokenizer(q).input_ids) for q in questions]
        q_lens = torch.tensor(q_lens, device=self.model.device).unsqueeze(1)

        # Create a range tensor [0, 1, 2, ... seq_len]
        seq_idx = torch.arange(
            shift_labels.shape[1], device=self.model.device
        ).unsqueeze(0)

        # Mask is True for response tokens (indices >= q_len - 1) AND valid padding
        # We set labels to -100 where the mask is False
        response_mask = (seq_idx >= (q_lens - 1)) & inputs.attention_mask[
            ..., 1:
        ].bool()
        shift_labels = shift_labels.masked_fill(~response_mask, -100)

        # Compute Loss
        # reduction='none' preserves the shape [Batch, Seq] so we can sum per sample
        loss_fct = nn.CrossEntropyLoss(reduction="none", ignore_index=-100)

        # We must flatten to [N, V] and [N] for CrossEntropyLoss, then reshape back
        token_losses = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )
        token_losses = token_losses.view(shift_labels.shape)

        # Sum loss (NLL) and negate to get Log Probability
        return -token_losses.sum(dim=-1)

    def apply_steering(self, coeff=1.0, prompt_len=0):
        """
        Applies steering vector to the model.
        BiPO typically adds the vector to every token position.
        """
        if self.steering_vector is None:
            raise ValueError("Calculate steering vector first.")

        def steering_hook(module, input, output):
            is_tuple = isinstance(output, tuple)
            target_act = output[0] if is_tuple else output

            # Get current sequence length being processed
            current_seq_len = target_act.shape[1]

            # If prompt_len > 0 is provided (e.g. for generation), we may choose
            # to only steer the generation or everything.
            if current_seq_len > prompt_len:
                target_act[:, prompt_len:, :] += coeff * self.steering_vector
            elif current_seq_len == 1:
                # Generation phase
                target_act += coeff * self.steering_vector
            else:
                # Apply to everything if prompt_len is 0
                target_act += coeff * self.steering_vector

            return (target_act,) + output[1:] if is_tuple else target_act

        self.handle = self._get_target_module().register_forward_hook(steering_hook)

    def remove_steering(self):
        if self.handle:
            self.handle.remove()
            self.handle = None

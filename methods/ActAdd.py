from .base import SteeringVectorMethod


class ActAdd(SteeringVectorMethod):
    def __init__(
        self, model, tokenizer, layer_idx, module_name="residual", sanity=False
    ):
        super().__init__(model, tokenizer, layer_idx, module_name)
        self.steering_vector = None
        self.handle = None
        self.sanity = sanity

    def calculate_steering_vector(self, pos_prompt, neg_prompt):
        """
        Calculates the vector: (Positive Activation - Negative Activation)
        at the last token position.
        """
        activations = []

        def capture_hook(module, input, output):
            # output is often a tuple (hidden_states, ...) in some models
            target_act = output[0] if isinstance(output, tuple) else output
            activations.append(target_act.detach())

        target_module = self._get_target_module()
        hook_handle = target_module.register_forward_hook(capture_hook)

        try:
            for prompt in [pos_prompt, neg_prompt]:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(
                    self.model.device
                )
                self.model(**inputs)

            # Extract last token activations: activations[0] is pos, [1] is neg
            # Shape: [batch, sequence_length, hidden_dim]
            pos_act = activations[0][:, -1, :]
            neg_act = activations[1][:, -1, :]

            self.steering_vector = pos_act - neg_act
            if self.sanity:
                print(
                    f"Steering vector calculated. Shape: {self.steering_vector.shape}"
                )

        finally:
            hook_handle.remove()

    def apply_steering(self, coeff=1.0):
        """
        Registers a forward hook to add the steering vector during generation.
        """
        if self.steering_vector is None:
            raise ValueError("Calculate steering vector first.")

        def steering_hook(module, input, output):
            # Handle tuple outputs common in Transformers
            if isinstance(output, tuple):
                modified_hidden = output[0] + (coeff * self.steering_vector)
                return (modified_hidden,) + output[1:]
            else:
                return output + (coeff * self.steering_vector)

        target_module = self._get_target_module()
        self.handle = target_module.register_forward_hook(steering_hook)
        if self.sanity:
            print(f"Steering applied with coefficient {coeff}")

    def remove_steering(self):
        if self.handle:
            self.handle.remove()
            self.handle = None
            # print("Steering hook removed.")

    def generate(self, coeff=1.0, **generate_kwargs):
        self.apply_steering(coeff=coeff)
        outputs = self.model.generate(**generate_kwargs)
        self.remove_steering()
        return outputs

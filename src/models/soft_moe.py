"""
SoftMoE Layer for Overcooked V2
Implements soft mixture-of-experts with temperature-controlled routing
"""

import jax
import jax.numpy as jnp
import keras
from keras import layers, ops


class SoftMoE(keras.Layer):
    """
    Soft Mixture of Experts layer

    Unlike hard routing, this uses soft assignment via temperature-controlled
    softmax, allowing gradients to flow through all experts during training.

    Args:
        token_dim: Input token dimension
        num_experts: Number of expert networks (4 for Overcooked V2)
        hidden_dim: Hidden dimension for each expert
        temperature: Temperature for soft routing (lower = more focused)
        dropout_rate: Dropout rate for regularization
    """

    def __init__(
        self,
        token_dim: int,
        num_experts: int = 4,
        hidden_dim: int = 256,
        temperature: float = 0.5,
        dropout_rate: float = 0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.token_dim = token_dim
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.dropout_rate = dropout_rate

        # Router: learns which expert to use
        self.router = keras.Sequential([
            layers.Dense(hidden_dim // 2, activation='relu', name='router_hidden'),
            layers.Dense(num_experts, name='router_logits')
        ], name='router')

        # Expert networks
        self.experts = []
        for i in range(num_experts):
            expert = keras.Sequential([
                layers.Dense(hidden_dim, activation='relu', name=f'expert_{i}_fc1'),
                layers.Dropout(dropout_rate, name=f'expert_{i}_dropout'),
                layers.Dense(token_dim, name=f'expert_{i}_fc2')
            ], name=f'expert_{i}')
            self.experts.append(expert)

    def call(self, x, training=False):
        """
        Forward pass with soft routing

        Args:
            x: Input tensor (B, token_dim)
            training: Whether in training mode

        Returns:
            output: Mixed expert outputs (B, token_dim)
            routing_weights: Expert weights for analysis (B, num_experts)
        """
        batch_size = ops.shape(x)[0]

        # Compute routing logits
        router_logits = self.router(x)  # (B, num_experts)

        # Soft routing with temperature
        routing_weights = ops.softmax(router_logits / self.temperature, axis=-1)  # (B, num_experts)

        # Apply each expert
        expert_outputs = []
        for expert in self.experts:
            expert_out = expert(x, training=training)  # (B, token_dim)
            expert_outputs.append(expert_out)

        # Stack expert outputs: (B, num_experts, token_dim)
        expert_outputs = ops.stack(expert_outputs, axis=1)

        # Weighted combination: (B, num_experts, 1) * (B, num_experts, token_dim)
        routing_weights_expanded = ops.expand_dims(routing_weights, axis=-1)  # (B, num_experts, 1)
        output = ops.sum(expert_outputs * routing_weights_expanded, axis=1)  # (B, token_dim)

        return output, routing_weights

    def get_config(self):
        config = super().get_config()
        config.update({
            'token_dim': self.token_dim,
            'num_experts': self.num_experts,
            'hidden_dim': self.hidden_dim,
            'temperature': self.temperature,
            'dropout_rate': self.dropout_rate,
        })
        return config


def create_expert_perturbation(routing_weights, expert_configs, strength=0.3):
    """
    Create MoE-aligned hidden state perturbations

    This biases the initial hidden state toward specific expert activation patterns.

    Args:
        routing_weights: Current routing weights from MoE (num_experts,)
        expert_configs: Target expert configuration [e0, e1, e2, e3]
        strength: Perturbation strength

    Returns:
        Perturbation vector aligned with expert preference
    """
    # Convert expert config to bias
    expert_bias = jnp.array(expert_configs, dtype=jnp.float32)
    expert_bias = expert_bias / (jnp.sum(expert_bias) + 1e-8)  # Normalize

    # Create perturbation that pushes routing toward desired experts
    # This is a simplified version - you'd ideally use the inverse router
    perturbation = jnp.outer(expert_bias, jnp.ones(256)) * strength

    return perturbation


if __name__ == '__main__':
    # Test SoftMoE
    print("Testing SoftMoE layer...")

    # Create layer
    moe = SoftMoE(token_dim=128, num_experts=4, hidden_dim=256, temperature=0.5)

    # Test forward pass
    batch_size = 8
    x = ops.random.normal((batch_size, 128))

    output, routing_weights = moe(x, training=False)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Routing weights shape: {routing_weights.shape}")
    print(f"\nExample routing weights (first sample):")
    print(routing_weights[0].numpy())
    print(f"Sum: {ops.sum(routing_weights[0]).numpy():.4f}")

    print("\nSoftMoE layer test passed!")

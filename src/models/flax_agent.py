"""
Overcooked V2 Agent using Flax (Pure JAX implementation)
Avoids Keras dependency issues with Python 3.13
"""

import jax
import jax.numpy as jnp
import jax.random as jr
from flax import linen as nn
from typing import Tuple, Optional
import numpy as np


class OvercookedV2Encoder(nn.Module):
    """CNN encoder for 30-channel observations"""
    output_dim: int = 128

    @nn.compact
    def __call__(self, x):
        # x shape: (B, H, W, 30)
        x = nn.Conv(32, kernel_size=(3, 3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(64, kernel_size=(3, 3), padding='SAME')(x)
        x = nn.relu(x)
        x = nn.Conv(64, kernel_size=(3, 3), padding='SAME')(x)
        x = nn.relu(x)

        x = x.reshape((x.shape[0], -1))  # Flatten
        x = nn.Dense(self.output_dim)(x)
        x = nn.relu(x)

        return x


class SoftMoE(nn.Module):
    """Soft Mixture of Experts"""
    token_dim: int
    num_experts: int = 4
    hidden_dim: int = 256
    temperature: float = 0.5

    @nn.compact
    def __call__(self, x, training: bool = False):
        batch_size = x.shape[0]

        # Router
        router_hidden = nn.Dense(self.hidden_dim // 2)(x)
        router_hidden = nn.relu(router_hidden)
        router_logits = nn.Dense(self.num_experts)(router_hidden)

        # Soft routing
        routing_weights = jax.nn.softmax(router_logits / self.temperature, axis=-1)

        # Experts
        expert_outputs = []
        for i in range(self.num_experts):
            expert_hidden = nn.Dense(self.hidden_dim, name=f'expert_{i}_fc1')(x)
            expert_hidden = nn.relu(expert_hidden)
            if training:
                expert_hidden = nn.Dropout(0.1)(expert_hidden, deterministic=False)
            expert_out = nn.Dense(self.token_dim, name=f'expert_{i}_fc2')(expert_hidden)
            expert_outputs.append(expert_out)

        # Stack and weight
        expert_outputs = jnp.stack(expert_outputs, axis=1)  # (B, num_experts, token_dim)
        routing_weights_expanded = jnp.expand_dims(routing_weights, axis=-1)  # (B, num_experts, 1)
        output = jnp.sum(expert_outputs * routing_weights_expanded, axis=1)  # (B, token_dim)

        return output, routing_weights


class GumbelActionHead(nn.Module):
    """Action head with Gumbel-Softmax"""
    num_actions: int = 6
    hidden_dim: int = 128
    temperature: float = 1.0

    @nn.compact
    def __call__(self, x, mask=None, training=False, rng=None):
        # Action logits
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        logits = nn.Dense(self.num_actions)(x)

        # Apply mask
        if mask is not None:
            logits = jnp.where(mask > 0, logits, -1e9)

        # Probabilities
        probs = jax.nn.softmax(logits, axis=-1)

        if training and rng is not None:
            # Gumbel-Softmax
            uniform = jr.uniform(rng, shape=logits.shape)
            gumbel_noise = -jnp.log(-jnp.log(uniform + 1e-8) + 1e-8)
            gumbel_logits = (logits + gumbel_noise) / self.temperature
            gumbel_probs = jax.nn.softmax(gumbel_logits, axis=-1)
            actions = jnp.argmax(gumbel_probs, axis=-1).astype(jnp.int32)
            action_probs = gumbel_probs
        else:
            if rng is not None:
                # Sample from categorical
                actions = jr.categorical(rng, logits, axis=-1).astype(jnp.int32)
            else:
                # Greedy
                actions = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            action_probs = probs

        # Log probs of selected actions
        log_probs = jnp.log(probs + 1e-8)
        selected_log_probs = jnp.take_along_axis(
            log_probs,
            jnp.expand_dims(actions, axis=-1),
            axis=-1
        ).squeeze(-1)

        return {
            'actions': actions,
            'logits': logits,
            'probs': probs,
            'log_probs': selected_log_probs,
            'action_probs': action_probs
        }


class OvercookedV2Agent(nn.Module):
    """Complete Overcooked V2 agent"""
    encoder_dim: int = 128
    moe_num_experts: int = 4
    moe_hidden_dim: int = 256
    moe_temperature: float = 0.5
    gru_hidden_dim: int = 256
    action_temperature: float = 1.0
    num_actions: int = 6

    @nn.compact
    def __call__(self, obs, hidden=None, mask=None, training=False, rng=None):
        batch_size = obs.shape[0]

        # Encoder
        features = OvercookedV2Encoder(output_dim=self.encoder_dim)(obs)

        # MoE
        moe_out, routing_weights = SoftMoE(
            token_dim=self.encoder_dim,
            num_experts=self.moe_num_experts,
            hidden_dim=self.moe_hidden_dim,
            temperature=self.moe_temperature
        )(features, training=training)

        # GRU
        if hidden is None:
            hidden = jnp.zeros((batch_size, self.gru_hidden_dim))

        gru_cell = nn.GRUCell(features=self.gru_hidden_dim)
        gru_out, new_hidden = gru_cell(hidden, moe_out)

        # Action head
        action_rng = None
        if rng is not None:
            action_rng = rng

        action_outputs = GumbelActionHead(
            num_actions=self.num_actions,
            hidden_dim=128,
            temperature=self.action_temperature
        )(gru_out, mask=mask, training=training, rng=action_rng)

        # Value head
        value = nn.Dense(1)(gru_out)

        return {
            'actions': action_outputs['actions'],
            'logits': action_outputs['logits'],
            'probs': action_outputs['probs'],
            'log_probs': action_outputs['log_probs'],
            'value': value,
            'hidden': new_hidden,
            'routing_weights': routing_weights,
            'features': features,
            'gru_out': gru_out
        }


def create_perturbed_hidden_state(base_hidden, key, sigma=0.1, expert_config=None, strength=0.3):
    """Create perturbed hidden state for IOP"""
    hidden_dim = base_hidden.shape[-1]

    # Gaussian noise
    key_gaussian, key_expert = jr.split(key)
    gaussian_noise = jr.normal(key_gaussian, base_hidden.shape) * sigma

    # Expert-aligned perturbation
    if expert_config is not None:
        expert_bias = jnp.array(expert_config, dtype=jnp.float32)
        expert_bias = expert_bias / (jnp.sum(expert_bias) + 1e-8)
        expert_direction = jr.normal(key_expert, (4, hidden_dim))
        expert_perturbation = jnp.dot(expert_bias, expert_direction) * strength
    else:
        expert_perturbation = 0.0

    return base_hidden + gaussian_noise + expert_perturbation


if __name__ == '__main__':
    # Test the agent
    print("Testing Flax OvercookedV2Agent...")

    # Create agent
    agent = OvercookedV2Agent(
        encoder_dim=128,
        moe_num_experts=4,
        gru_hidden_dim=256
    )

    # Initialize
    key = jr.PRNGKey(42)
    batch_size = 4
    obs = jr.normal(key, (batch_size, 4, 5, 30))

    # Initialize parameters
    key, init_key, forward_key = jr.split(key, 3)
    variables = agent.init(init_key, obs, rng=init_key)

    print("Parameters initialized")
    print(f"Param shapes: {jax.tree_util.tree_map(lambda x: x.shape, variables['params'])}")

    # Forward pass
    outputs = agent.apply(variables, obs, training=True, rng=forward_key)

    print(f"\nForward pass successful!")
    print(f"  Actions shape: {outputs['actions'].shape}")
    print(f"  Logits shape: {outputs['logits'].shape}")
    print(f"  Value shape: {outputs['value'].shape}")
    print(f"  Hidden shape: {outputs['hidden'].shape}")
    print(f"  Routing weights shape: {outputs['routing_weights'].shape}")

    print(f"\nExample outputs:")
    print(f"  Actions: {outputs['actions']}")
    print(f"  Routing weights (first sample): {outputs['routing_weights'][0]}")

    print("\nFlax agent test passed!")

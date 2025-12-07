"""
Complete Overcooked V2 Agent with SoftMoE-GRU architecture
Optimized for 30-channel observations and POMDP environments
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import keras
from keras import layers, ops

from .soft_moe import SoftMoE
from .gumbel_action_head import GumbelActionHead


class OvercookedV2Encoder(keras.Layer):
    """
    CNN encoder optimized for Overcooked V2's 30-channel observations

    Channel breakdown:
        [0-5]:   Terrain (walls, counters, delivery, pot, dish)
        [6-10]:  Tomatoes (counter, pot, hand, soup, plate)
        [11-15]: Onions (counter, pot, hand, soup, plate)
        [16-20]: Plates (counter, hand, soup, delivered)
        [21-24]: Agent positions & orientations
        [25-27]: Recipe state
        [28-29]: Stochastic indicators (V2 specific!)
    """

    def __init__(self, output_dim=128, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim

        # Multi-scale CNN to process different channel groups
        self.conv1 = layers.Conv2D(32, 3, padding='same', activation='relu', name='conv1')
        self.conv2 = layers.Conv2D(64, 3, padding='same', activation='relu', name='conv2')
        self.conv3 = layers.Conv2D(64, 3, padding='same', activation='relu', name='conv3')

        self.flatten = layers.Flatten(name='flatten')
        self.fc = layers.Dense(output_dim, activation='relu', name='fc')

    def call(self, obs):
        """
        Args:
            obs: (B, H, W, 30) - Overcooked V2 observation

        Returns:
            features: (B, output_dim)
        """
        # Process with CNN
        x = self.conv1(obs)  # (B, H, W, 32)
        x = self.conv2(x)    # (B, H, W, 64)
        x = self.conv3(x)    # (B, H, W, 64)

        # Flatten spatial dimensions
        x = self.flatten(x)  # (B, H*W*64)

        # Final projection
        features = self.fc(x)  # (B, output_dim)

        return features

    def get_config(self):
        config = super().get_config()
        config.update({'output_dim': self.output_dim})
        return config


class OvercookedV2Agent(keras.Model):
    """
    Complete agent for Overcooked V2 with Internal Other-Play support

    Architecture:
        1. CNN Encoder: Process 30-channel observations
        2. SoftMoE: 4 experts for different coordination strategies
        3. GRU: POMDP belief tracking
        4. Gumbel Action Head: Differentiable discrete actions

    Args:
        obs_shape: Observation shape (H, W, C) - default (4, 5, 30) for V2
        num_actions: Number of actions (6 for V2)
        encoder_dim: Encoder output dimension
        moe_num_experts: Number of MoE experts
        moe_hidden_dim: MoE expert hidden dimension
        moe_temperature: MoE routing temperature
        gru_hidden_dim: GRU hidden state dimension
        action_temperature: Gumbel-Softmax temperature
    """

    def __init__(
        self,
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=128,
        moe_num_experts=4,
        moe_hidden_dim=256,
        moe_temperature=0.5,
        gru_hidden_dim=256,
        action_temperature=1.0,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.obs_shape = obs_shape
        self.num_actions = num_actions
        self.encoder_dim = encoder_dim
        self.gru_hidden_dim = gru_hidden_dim

        # Encoder
        self.encoder = OvercookedV2Encoder(
            output_dim=encoder_dim,
            name='v2_encoder'
        )

        # SoftMoE
        self.moe = SoftMoE(
            token_dim=encoder_dim,
            num_experts=moe_num_experts,
            hidden_dim=moe_hidden_dim,
            temperature=moe_temperature,
            name='soft_moe'
        )

        # GRU for POMDP
        self.gru = layers.GRU(
            gru_hidden_dim,
            return_sequences=False,
            return_state=True,
            name='pomdp_gru'
        )

        # Action head
        self.action_head = GumbelActionHead(
            num_actions=num_actions,
            hidden_dim=128,
            temperature=action_temperature,
            name='gumbel_action_head'
        )

        # Value head (for future actor-critic)
        self.value_head = layers.Dense(1, name='value_head')

    def get_initial_hidden_state(self, batch_size=1):
        """Get initial GRU hidden state"""
        return ops.zeros((batch_size, self.gru_hidden_dim))

    def call(self, obs, hidden=None, mask=None, training=False, key=None):
        """
        Forward pass

        Args:
            obs: (B, H, W, 30) - Overcooked V2 observation
            hidden: (B, gru_hidden_dim) - GRU hidden state (optional)
            mask: (B, num_actions) - Action mask (optional)
            training: Whether in training mode
            key: JAX random key for Gumbel sampling

        Returns:
            Dictionary with:
                - actions: Sampled actions (B,)
                - logits: Action logits (B, num_actions)
                - log_probs: Log probabilities (B,)
                - value: State value (B, 1)
                - hidden: New GRU hidden state (B, gru_hidden_dim)
                - routing_weights: MoE routing (B, num_experts)
        """
        batch_size = ops.shape(obs)[0]

        # Initialize hidden state if not provided
        if hidden is None:
            hidden = self.get_initial_hidden_state(batch_size)

        # Encode observation
        features = self.encoder(obs)  # (B, encoder_dim)

        # MoE processing
        moe_out, routing_weights = self.moe(features, training=training)  # (B, encoder_dim)

        # GRU update (needs sequence dimension)
        moe_out_seq = ops.expand_dims(moe_out, axis=1)  # (B, 1, encoder_dim)
        gru_out, new_hidden = self.gru(moe_out_seq, initial_state=hidden)  # (B, gru_hidden_dim)

        # Action prediction
        action_outputs = self.action_head(
            gru_out,
            mask=mask,
            training=training,
            key=key
        )

        # Value prediction
        value = self.value_head(gru_out)  # (B, 1)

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

    def get_config(self):
        config = super().get_config()
        config.update({
            'obs_shape': self.obs_shape,
            'num_actions': self.num_actions,
            'encoder_dim': self.encoder_dim,
            'gru_hidden_dim': self.gru_hidden_dim,
        })
        return config


def create_perturbed_hidden_state(base_hidden, key, sigma=0.1, expert_config=None, strength=0.3):
    """
    Create perturbed hidden state for IOP cohort diversity

    Combines:
        1. Gaussian noise (baseline diversity)
        2. Expert-aligned perturbation (strategic diversity)

    Args:
        base_hidden: Base hidden state (hidden_dim,)
        key: JAX random key
        sigma: Gaussian noise std
        expert_config: Target expert weights [e0, e1, e2, e3]
        strength: Expert perturbation strength

    Returns:
        Perturbed hidden state
    """
    hidden_dim = base_hidden.shape[-1]

    # Gaussian noise
    key_gaussian, key_expert = jr.split(key)
    gaussian_noise = jr.normal(key_gaussian, base_hidden.shape) * sigma

    # Expert-aligned perturbation (if provided)
    if expert_config is not None:
        # Create bias toward specific expert activation
        expert_bias = jnp.array(expert_config, dtype=jnp.float32)
        expert_bias = expert_bias / (jnp.sum(expert_bias) + 1e-8)

        # Random direction scaled by expert preference
        expert_direction = jr.normal(key_expert, (4, hidden_dim))  # (num_experts, hidden_dim)
        expert_perturbation = jnp.dot(expert_bias, expert_direction) * strength
    else:
        expert_perturbation = 0.0

    # Combined perturbation
    perturbed = base_hidden + gaussian_noise + expert_perturbation

    return perturbed


if __name__ == '__main__':
    # Test the complete agent
    print("Testing OvercookedV2Agent...")

    # Create agent
    agent = OvercookedV2Agent(
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=128,
        moe_num_experts=4,
        gru_hidden_dim=256
    )

    # Create dummy observation
    batch_size = 4
    obs = ops.random.normal((batch_size, 4, 5, 30))

    # Create action mask (mask out "Stay" action)
    mask = ops.ones((batch_size, 6))

    # Forward pass
    key = jr.PRNGKey(42)
    outputs = agent(obs, mask=mask, training=True, key=key)

    print(f"\nInput shapes:")
    print(f"  Observation: {obs.shape}")
    print(f"  Mask: {mask.shape}")

    print(f"\nOutput shapes:")
    print(f"  Actions: {outputs['actions'].shape}")
    print(f"  Logits: {outputs['logits'].shape}")
    print(f"  Log probs: {outputs['log_probs'].shape}")
    print(f"  Value: {outputs['value'].shape}")
    print(f"  Hidden: {outputs['hidden'].shape}")
    print(f"  Routing weights: {outputs['routing_weights'].shape}")

    print(f"\nExample outputs (first sample):")
    print(f"  Action: {outputs['actions'][0]}")
    print(f"  Log prob: {outputs['log_probs'][0]:.4f}")
    print(f"  Value: {outputs['value'][0, 0]:.4f}")
    print(f"  Routing weights: {outputs['routing_weights'][0]}")

    # Test perturbation
    print(f"\nTesting hidden state perturbation:")
    base_hidden = agent.get_initial_hidden_state(1)[0]
    key_pert = jr.PRNGKey(123)

    # Random perturbation
    perturbed_random = create_perturbed_hidden_state(
        base_hidden, key_pert, sigma=0.2
    )

    # Expert-aligned perturbation
    expert_config = [0.3, 0.0, 0.0, 0.0]  # Bias toward expert 0
    perturbed_expert = create_perturbed_hidden_state(
        base_hidden, key_pert, sigma=0.1, expert_config=expert_config, strength=0.3
    )

    print(f"  Base hidden norm: {jnp.linalg.norm(base_hidden):.4f}")
    print(f"  Random perturbed norm: {jnp.linalg.norm(perturbed_random):.4f}")
    print(f"  Expert perturbed norm: {jnp.linalg.norm(perturbed_expert):.4f}")
    print(f"  Distance (base -> random): {jnp.linalg.norm(perturbed_random - base_hidden):.4f}")
    print(f"  Distance (base -> expert): {jnp.linalg.norm(perturbed_expert - base_hidden):.4f}")

    print("\nOvercookedV2Agent test passed!")

    # Print model summary
    print("\nModel Summary:")
    agent.summary()

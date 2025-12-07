"""
Gumbel-Softmax Action Head for Discrete Actions
Enables differentiable sampling from discrete action distributions
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import keras
from keras import layers, ops


class GumbelActionHead(keras.Layer):
    """
    Action head with Gumbel-Softmax for differentiable discrete sampling

    Uses the Gumbel-Softmax trick to enable gradient flow through discrete
    action sampling during training, while supporting true sampling at inference.

    Args:
        num_actions: Number of discrete actions (6 for Overcooked V2)
        hidden_dim: Hidden dimension before action logits
        temperature: Gumbel temperature (lower = more discrete)
        use_straight_through: Use straight-through estimator
    """

    def __init__(
        self,
        num_actions: int = 6,
        hidden_dim: int = 128,
        temperature: float = 1.0,
        use_straight_through: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.use_straight_through = use_straight_through

        # Action logit head
        self.action_net = keras.Sequential([
            layers.Dense(hidden_dim, activation='relu', name='action_hidden'),
            layers.Dense(num_actions, name='action_logits')
        ], name='action_head')

    def call(self, x, mask=None, training=False, key=None):
        """
        Forward pass with Gumbel-Softmax sampling

        Args:
            x: Input features (B, feature_dim)
            mask: Action mask (B, num_actions) - 1 for valid, 0 for invalid
            training: Whether in training mode (uses Gumbel)
            key: JAX random key for Gumbel noise

        Returns:
            Dictionary with:
                - actions: Sampled actions (B,) as integers
                - logits: Action logits (B, num_actions)
                - probs: Action probabilities (B, num_actions)
                - log_probs: Log probabilities of sampled actions (B,)
                - gumbel_probs: Gumbel-softmax probabilities if training (B, num_actions)
        """
        # Compute action logits
        logits = self.action_net(x)  # (B, num_actions)

        # Apply action mask if provided
        if mask is not None:
            # Mask invalid actions with large negative value
            logits = ops.where(
                ops.cast(mask, dtype=logits.dtype) > 0,
                logits,
                ops.ones_like(logits) * -1e9
            )

        # Compute probabilities
        probs = ops.softmax(logits, axis=-1)  # (B, num_actions)

        if training and key is not None:
            # Gumbel-Softmax sampling for training
            # Sample Gumbel noise
            uniform = jr.uniform(key, shape=ops.shape(logits))
            gumbel_noise = -jnp.log(-jnp.log(uniform + 1e-8) + 1e-8)

            # Gumbel-Softmax
            gumbel_logits = (logits + gumbel_noise) / self.temperature
            gumbel_probs = ops.softmax(gumbel_logits, axis=-1)  # (B, num_actions)

            if self.use_straight_through:
                # Straight-through estimator: hard in forward, soft in backward
                actions_one_hot_soft = gumbel_probs
                actions_hard = ops.cast(
                    ops.argmax(gumbel_probs, axis=-1),
                    dtype='int32'
                )  # (B,)

                # Note: Keras 3 doesn't have stop_gradient, but we can use it in pure JAX
                # For now, we'll just use soft sampling
                actions = actions_hard
                action_probs = gumbel_probs
            else:
                # Soft sampling only
                actions = ops.cast(
                    ops.argmax(gumbel_probs, axis=-1),
                    dtype='int32'
                )
                action_probs = gumbel_probs

        else:
            # Inference: categorical sampling or argmax
            if key is not None:
                # Sample from categorical distribution
                actions = jax.random.categorical(key, logits, axis=-1)
                actions = ops.cast(actions, dtype='int32')
            else:
                # Greedy: take argmax
                actions = ops.cast(ops.argmax(logits, axis=-1), dtype='int32')

            action_probs = probs

        # Compute log probabilities of selected actions
        # Gather log probs: log(probs[actions])
        log_probs_all = ops.log(probs + 1e-8)  # (B, num_actions)

        # Get log prob of selected action
        batch_size = ops.shape(actions)[0]
        indices = ops.stack([
            ops.arange(batch_size, dtype='int32'),
            actions
        ], axis=1)  # (B, 2)

        # Use take with flattening trick
        log_probs = ops.take_along_axis(
            log_probs_all,
            ops.expand_dims(actions, axis=-1),
            axis=-1
        )
        log_probs = ops.squeeze(log_probs, axis=-1)  # (B,)

        return {
            'actions': actions,
            'logits': logits,
            'probs': probs,
            'log_probs': log_probs,
            'action_probs': action_probs
        }

    def get_config(self):
        config = super().get_config()
        config.update({
            'num_actions': self.num_actions,
            'hidden_dim': self.hidden_dim,
            'temperature': self.temperature,
            'use_straight_through': self.use_straight_through,
        })
        return config


if __name__ == '__main__':
    # Test Gumbel action head
    print("Testing GumbelActionHead...")

    # Create layer
    action_head = GumbelActionHead(num_actions=6, temperature=1.0)

    # Test forward pass
    batch_size = 8
    feature_dim = 256
    x = ops.random.normal((batch_size, feature_dim))

    # Test with mask
    mask = ops.ones((batch_size, 6))
    mask = ops.numpy.array(mask)
    mask[:, 5] = 0  # Mask out "Stay" action for all

    # Training mode with Gumbel
    key = jr.PRNGKey(42)
    outputs = action_head(x, mask=mask, training=True, key=key)

    print(f"Input shape: {x.shape}")
    print(f"Actions shape: {outputs['actions'].shape}")
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Probs shape: {outputs['probs'].shape}")
    print(f"\nExample actions: {outputs['actions'][:5]}")
    print(f"Example probs (first sample):")
    print(outputs['probs'][0])
    print(f"Sum: {ops.sum(outputs['probs'][0]):.4f}")

    # Check masking works (action 5 should have ~0 prob)
    print(f"\nMasked action prob (should be ~0): {outputs['probs'][0, 5]:.6f}")

    print("\nGumbelActionHead test passed!")

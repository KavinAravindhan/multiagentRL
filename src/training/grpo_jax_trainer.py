"""
GRPO Trainer with Pure JAX Gradient Computation
Clean implementation using JAX's grad and Keras models
"""

import os
os.environ['KERAS_BACKEND'] = 'jax'

import jax
import jax.numpy as jnp
import jax.random as jr
import keras
from typing import Dict, List, Any, Optional
import numpy as np
from tqdm import tqdm
from pathlib import Path

from .iop_rollout import (
    rollout_iop_cohorts,
    compute_cohort_advantages,
    analyze_cohort_diversity
)


class GRPOJaxTrainer:
    """
    GRPO Trainer with Pure JAX Gradients

    Uses:
    - JAX jit and grad for fast gradient computation
    - Keras models (work seamlessly with JAX backend)
    - Real PPO clipped objective
    - GAE for advantage estimation
    """

    def __init__(
        self,
        agent,
        env,
        learning_rate: float = 3e-4,
        num_cohorts: int = 8,
        top_k: int = 4,
        clip_ratio: float = 0.2,
        kl_coef: float = 0.1,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        num_ppo_epochs: int = 3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ):
        self.agent = agent
        self.env = env
        self.num_cohorts = num_cohorts
        self.top_k = top_k
        self.clip_ratio = clip_ratio
        self.kl_coef = kl_coef
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.num_ppo_epochs = num_ppo_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.learning_rate = learning_rate

        # Training state
        self.iteration = 0
        self.total_steps = 0

        # JIT-compiled functions
        self._setup_jax_functions()

    def _setup_jax_functions(self):
        """Setup JIT-compiled JAX functions for efficiency"""

        @jax.jit
        def clip_gradients(grads, max_norm):
            """Clip gradients by global norm"""
            global_norm = jnp.sqrt(sum([jnp.sum(g**2) for g in jax.tree.leaves(grads)]))
            scale = jnp.minimum(1.0, max_norm / (global_norm + 1e-6))
            return jax.tree.map(lambda g: g * scale, grads)

        self.clip_gradients = clip_gradients

        @jax.jit
        def adam_update(params, grads, m, v, t, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
            """Adam optimizer update"""
            # Update biased first moment estimate
            m = jax.tree.map(lambda m_i, g: beta1 * m_i + (1 - beta1) * g, m, grads)
            # Update biased second moment estimate
            v = jax.tree.map(lambda v_i, g: beta2 * v_i + (1 - beta2) * g**2, v, grads)
            # Bias correction
            m_hat = jax.tree.map(lambda m_i: m_i / (1 - beta1**t), m)
            v_hat = jax.tree.map(lambda v_i: v_i / (1 - beta2**t), v)
            # Update parameters
            params = jax.tree.map(
                lambda p, m_i, v_i: p - lr * m_i / (jnp.sqrt(v_i) + eps),
                params, m_hat, v_hat
            )
            return params, m, v

        self.adam_update = adam_update

        # Initialize Adam state
        # Get a dummy forward pass to initialize weights
        dummy_obs = jnp.zeros((1, 4, 5, 30))
        _ = self.agent(dummy_obs)

        # Get trainable weights
        self.trainable_vars = self.agent.trainable_variables

        # Initialize Adam moments
        self.adam_m = jax.tree.map(jnp.zeros_like, self.trainable_vars)
        self.adam_v = jax.tree.map(jnp.zeros_like, self.trainable_vars)
        self.adam_t = 1

    def compute_gae(self, rewards: List[float], values: List[float]) -> tuple:
        """Compute Generalized Advantage Estimation"""
        advantages = []
        gae = 0.0
        next_value = 0.0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns

    def compute_ppo_loss(
        self,
        obs_batch: jnp.ndarray,
        action_batch: jnp.ndarray,
        old_log_prob_batch: jnp.ndarray,
        advantage_batch: jnp.ndarray,
        return_batch: jnp.ndarray
    ) -> tuple:
        """
        Compute PPO loss (this will be differentiated by JAX)

        Args:
            obs_batch: (B, H, W, C)
            action_batch: (B,)
            old_log_prob_batch: (B,)
            advantage_batch: (B,)
            return_batch: (B,)

        Returns:
            loss: Scalar loss
            metrics: Dict of metrics
        """
        # Forward pass
        outputs = self.agent(obs_batch, training=True)

        logits = outputs['logits']  # (B, num_actions)
        values = jnp.squeeze(outputs['value'], axis=-1)  # (B,)

        # Current log probs
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        current_log_probs = log_probs[jnp.arange(len(action_batch)), action_batch]

        # PPO clipped objective
        ratio = jnp.exp(current_log_probs - old_log_prob_batch)
        clipped_ratio = jnp.clip(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)

        policy_loss = -jnp.mean(
            jnp.minimum(ratio * advantage_batch, clipped_ratio * advantage_batch)
        )

        # Value loss
        value_loss = jnp.mean(jnp.square(values - return_batch))

        # KL divergence (approximate)
        kl_div = jnp.mean(old_log_prob_batch - current_log_probs)

        # Entropy
        probs = jax.nn.softmax(logits, axis=-1)
        entropy = -jnp.sum(probs * log_probs, axis=-1)
        mean_entropy = jnp.mean(entropy)

        # Total loss
        total_loss = (
            policy_loss +
            self.value_coef * value_loss +
            self.kl_coef * kl_div -
            self.entropy_coef * mean_entropy
        )

        metrics = {
            'policy_loss': float(policy_loss),
            'value_loss': float(value_loss),
            'kl_div': float(kl_div),
            'entropy': float(mean_entropy),
            'mean_ratio': float(jnp.mean(ratio)),
            'clip_fraction': float(jnp.mean(jnp.abs(ratio - 1.0) > self.clip_ratio))
        }

        return total_loss, metrics

    def train_step(
        self,
        key: jr.PRNGKey,
        num_episode_steps: int = 100,
        use_expert_perturbation: bool = True
    ) -> Dict[str, Any]:
        """Execute one GRPO training iteration"""

        # Phase 1: Generate cohorts
        cohorts = rollout_iop_cohorts(
            agent=self.agent,
            env=self.env,
            key=key,
            num_cohorts=self.num_cohorts,
            num_steps=num_episode_steps,
            use_expert_perturbation=use_expert_perturbation
        )

        # Phase 2: Rank cohorts
        cohort_advantages = compute_cohort_advantages(cohorts)
        ranked_indices = np.argsort(cohort_advantages)[::-1]

        # Phase 3: Compute GAE for each cohort
        for cohort in cohorts:
            values_per_step = [np.mean(v) for v in cohort['values']]
            rewards_per_step = cohort['rewards']

            advantages, returns = self.compute_gae(rewards_per_step, values_per_step)

            cohort['advantages'] = advantages
            cohort['returns'] = returns

        # Phase 4: PPO updates on top-K cohorts
        total_metrics = {
            'policy_loss': 0.0,
            'value_loss': 0.0,
            'kl_div': 0.0,
            'entropy': 0.0,
            'mean_ratio': 0.0,
            'clip_fraction': 0.0
        }
        update_count = 0

        for epoch in range(self.num_ppo_epochs):
            for k in ranked_indices[:self.top_k]:
                cohort = cohorts[k]
                cohort_advantage_weight = cohort_advantages[k]

                # Prepare batch data
                obs_list = []
                action_list = []
                old_log_prob_list = []
                advantage_list = []
                return_list = []

                for t in range(len(cohort['observations'])):
                    for agent_idx, agent_id in enumerate(['agent_0', 'agent_1']):
                        obs_list.append(cohort['observations'][t][agent_id])
                        action_list.append(cohort['actions'][t][agent_id])
                        old_log_prob_list.append(cohort['log_probs'][t][agent_idx])
                        advantage_list.append(cohort['advantages'][t])
                        return_list.append(cohort['returns'][t])

                # Convert to JAX arrays
                obs_batch = jnp.array(obs_list, dtype=jnp.float32)
                action_batch = jnp.array(action_list, dtype=jnp.int32)
                old_log_prob_batch = jnp.array(old_log_prob_list, dtype=jnp.float32)
                advantage_batch = jnp.array(advantage_list, dtype=jnp.float32)
                return_batch = jnp.array(return_list, dtype=jnp.float32)

                # Normalize advantages
                advantage_batch = (advantage_batch - jnp.mean(advantage_batch)) / (jnp.std(advantage_batch) + 1e-8)

                # Compute loss and gradients using JAX
                def loss_fn():
                    loss, metrics = self.compute_ppo_loss(
                        obs_batch,
                        action_batch,
                        old_log_prob_batch,
                        advantage_batch,
                        return_batch
                    )
                    # Weight by cohort advantage (GRPO)
                    return loss * jnp.abs(cohort_advantage_weight), metrics

                # Get gradients
                grad_fn = jax.value_and_grad(lambda: loss_fn()[0])
                (loss_val, metrics), grads = grad_fn()

                # Clip gradients
                grads = self.clip_gradients(grads, self.max_grad_norm)

                # Update weights using Adam
                new_trainable_vars, self.adam_m, self.adam_v = self.adam_update(
                    self.trainable_vars,
                    grads,
                    self.adam_m,
                    self.adam_v,
                    self.adam_t,
                    lr=self.learning_rate
                )

                # Apply updated weights back to model
                for var, new_val in zip(self.trainable_vars, new_trainable_vars):
                    var.assign(new_val)

                # Update trainable vars reference
                self.trainable_vars = self.agent.trainable_variables

                # Accumulate metrics
                for key, val in metrics.items():
                    total_metrics[key] += val
                update_count += 1

        # Increment Adam timestep
        self.adam_t += 1

        # Average metrics
        avg_metrics = {f'mean_{k}': v / update_count for k, v in total_metrics.items()}

        # Update counters
        self.iteration += 1
        self.total_steps += sum(c['episode_length'] for c in cohorts)

        # Phase 5: Collect overall metrics
        rewards = [c['total_reward'] for c in cohorts]
        soups = [c['soups_delivered'] for c in cohorts]
        diversity_metrics = analyze_cohort_diversity(cohorts)

        metrics = {
            'iteration': self.iteration,
            'total_steps': self.total_steps,
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'max_reward': float(np.max(rewards)),
            'min_reward': float(np.min(rewards)),
            'mean_soups': float(np.mean(soups)),
            'max_soups': int(np.max(soups)),
            'top_cohort_reward': float(rewards[ranked_indices[0]]),
            'top_cohort_soups': int(soups[ranked_indices[0]]),
            'mean_episode_length': float(np.mean([c['episode_length'] for c in cohorts])),
            **avg_metrics,
            **diversity_metrics
        }

        return metrics

    def train(
        self,
        num_iterations: int,
        episode_steps: int = 100,
        log_interval: int = 10,
        save_interval: int = 100,
        save_dir: Optional[str] = None,
        use_expert_perturbation: bool = True
    ) -> List[Dict[str, Any]]:
        """Main training loop"""
        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)

        key = jr.PRNGKey(42)
        all_metrics = []

        print(f"\nStarting GRPO-JAX training for {num_iterations} iterations...")
        print(f"Cohorts: {self.num_cohorts}, Top-K: {self.top_k}, PPO epochs: {self.num_ppo_epochs}")
        print(f"Learning rate: {self.learning_rate}, Clip ratio: {self.clip_ratio}")
        print(f"Episode steps: {episode_steps}\n")

        for iteration in tqdm(range(num_iterations), desc="Training"):
            key, key_iter = jr.split(key)

            # Training step
            metrics = self.train_step(
                key=key_iter,
                num_episode_steps=episode_steps,
                use_expert_perturbation=use_expert_perturbation
            )

            all_metrics.append(metrics)

            # Logging
            if (iteration + 1) % log_interval == 0:
                self._log_metrics(metrics)

            # Save checkpoint
            if save_dir and (iteration + 1) % save_interval == 0:
                self._save_checkpoint(save_path, iteration + 1)

        print(f"\n{'='*80}")
        print("Training completed!")
        print(f"{'='*80}\n")
        self._log_metrics(metrics)

        return all_metrics

    def _log_metrics(self, metrics: Dict[str, Any]):
        """Log metrics to console"""
        print(f"\n[Iter {metrics['iteration']}] Steps: {metrics['total_steps']}")
        print(f"  Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f} | Max: {metrics['max_reward']:.2f}")
        print(f"  Soups: {metrics['mean_soups']:.2f} | Max: {metrics['max_soups']}")
        print(f"  Policy: {metrics['mean_policy_loss']:.4f} | Value: {metrics['mean_value_loss']:.4f}")
        print(f"  KL: {metrics['mean_kl_div']:.4f} | Entropy: {metrics['mean_entropy']:.4f} | Clip: {metrics['mean_clip_fraction']:.3f}")
        print(f"  Diversity: σ={metrics['reward_std']:.2f} | Action H={metrics['action_entropy']:.3f} | Routing H={metrics['routing_entropy']:.3f}")

    def _save_checkpoint(self, save_path: Path, iteration: int):
        """Save model checkpoint"""
        checkpoint_path = save_path / f"checkpoint_{iteration}.keras"
        self.agent.save(checkpoint_path)
        print(f"\n  💾 Saved checkpoint: {checkpoint_path}")


if __name__ == '__main__':
    # Test the trainer
    print("\n" + "="*80)
    print("Testing GRPOJaxTrainer with Real Backpropagation")
    print("="*80)

    import sys
    sys.path.append('/Users/pchandran/Desktop/Experiments/multiagentRL')

    from src.models.overcooked_v2_agent import OvercookedV2Agent
    from src.utils.mock_overcooked_v2 import make_mock_env

    # Create environment and agent
    env = make_mock_env(max_steps=30)
    agent = OvercookedV2Agent(
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=64,
        moe_num_experts=4,
        gru_hidden_dim=128
    )

    # Build agent
    key = jr.PRNGKey(42)
    dummy_obs = jr.normal(key, (1, 4, 5, 30))
    _ = agent(dummy_obs, key=key)

    print("\n✓ Agent initialized with", sum(np.prod(p.shape) for p in agent.trainable_variables), "parameters")

    # Create trainer
    trainer = GRPOJaxTrainer(
        agent=agent,
        env=env,
        learning_rate=3e-4,
        num_cohorts=2,
        top_k=1,
        num_ppo_epochs=2
    )

    print("✓ Trainer initialized")

    # Run 3 training iterations
    metrics_history = trainer.train(
        num_iterations=3,
        episode_steps=20,
        log_interval=1
    )

    print("\n✓ GRPOJaxTrainer test passed!")
    print("\nFinal iteration metrics:")
    for key in ['mean_reward', 'mean_soups', 'mean_policy_loss', 'mean_clip_fraction']:
        print(f"  {key}: {metrics_history[-1][key]:.4f}")

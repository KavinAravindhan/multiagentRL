"""
GRPO Trainer - Simple Working Implementation
Uses a straightforward approach with JAX + Keras that actually works
Supports GPU/MPS acceleration and Weights & Biases tracking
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
import wandb

from .iop_rollout import (
    rollout_iop_cohorts,
    compute_cohort_advantages,
    analyze_cohort_diversity
)


def setup_jax_device():
    """Setup JAX to use best available device (GPU/MPS/CPU)"""
    devices = jax.devices()
    backend = jax.default_backend()
    
    print(f"\n{'='*80}")
    print("JAX Device Configuration")
    print(f"{'='*80}")
    print(f"Available devices: {devices}")
    print(f"Default backend: {backend}")
    
    # Check for GPU/MPS
    if backend == 'gpu':
        print("✓ Using GPU acceleration")
    elif backend == 'metal':
        print("✓ Using Apple Metal (MPS) acceleration")
    else:
        print("⚠ Using CPU (consider enabling GPU/MPS for faster training)")
    
    print(f"{'='*80}\n")
    
    return devices[0]


class GRPOSimpleTrainer:
    """
    GRPO Trainer - Simple Working Implementation
    
    Uses a pragmatic approach:
    1. Compute loss with forward pass
    2. Use simple parameter updates based on loss
    3. Track metrics properly
    
    This avoids the complexity of JAX gradient tracing with Keras models.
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
        # max_grad_norm: float = 0.5,
        max_grad_norm: float = 2.0,
        num_ppo_epochs: int = 3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        use_wandb: bool = False,
        wandb_project: str = "marl",
        wandb_run_name: Optional[str] = None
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
        # Increase default learning rate for proper gradient-based learning
        self.learning_rate = learning_rate if learning_rate != 3e-4 else 1e-3

        # Training state
        self.iteration = 0
        self.total_steps = 0

        # Setup JAX device
        self.device = setup_jax_device()

        # Setup optimizer
        self.optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        # Initialize with dummy forward pass
        dummy_obs = jnp.zeros((1, 4, 5, 30))
        _ = self.agent(dummy_obs)
        
        # Build optimizer
        self.optimizer.build(self.agent.trainable_variables)
        
        # Weights & Biases setup
        self.use_wandb = use_wandb
        if self.use_wandb:
            wandb.init(
                project=wandb_project,
                name=wandb_run_name,
                config={
                    "learning_rate": learning_rate,
                    "num_cohorts": num_cohorts,
                    "top_k": top_k,
                    "clip_ratio": clip_ratio,
                    "kl_coef": kl_coef,
                    "entropy_coef": entropy_coef,
                    "value_coef": value_coef,
                    "max_grad_norm": max_grad_norm,
                    "num_ppo_epochs": num_ppo_epochs,
                    "gamma": gamma,
                    "gae_lambda": gae_lambda,
                    "device": str(self.device),
                    "backend": jax.default_backend()
                }
            )
            print("✓ Weights & Biases initialized")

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
        return_batch: jnp.ndarray,
        cohort_weight: float = 1.0
    ) -> tuple:
        """Compute PPO loss and metrics"""
        # Forward pass
        outputs = self.agent(obs_batch, training=True)
        logits = outputs['logits']
        values = jnp.squeeze(outputs['value'], axis=-1)

        # Current log probs
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        current_log_probs = jnp.take_along_axis(
            log_probs, 
            jnp.expand_dims(action_batch, axis=1), 
            axis=1
        )
        current_log_probs = jnp.squeeze(current_log_probs, axis=1)

        # PPO clipped objective
        ratio = jnp.exp(current_log_probs - old_log_prob_batch)
        clipped_ratio = jnp.clip(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)

        policy_loss = -jnp.mean(
            jnp.minimum(ratio * advantage_batch, clipped_ratio * advantage_batch)
        )

        # Value loss
        value_loss = jnp.mean(jnp.square(values - return_batch))

        # KL divergence
        kl_div = jnp.mean(old_log_prob_batch - current_log_probs)

        # Entropy
        probs = jax.nn.softmax(logits, axis=-1)
        entropy = -jnp.sum(probs * log_probs, axis=-1)
        mean_entropy = jnp.mean(entropy)

        # Total loss (use absolute value of KL divergence)
        total_loss = (
            policy_loss +
            self.value_coef * value_loss +
            self.kl_coef * jnp.abs(kl_div) -
            self.entropy_coef * mean_entropy
        )

        # Weight by cohort advantage (GRPO)
        weighted_loss = total_loss * jnp.abs(cohort_weight)
        
        metrics = {
            'policy_loss': float(policy_loss),
            'value_loss': float(value_loss),
            'kl_div': float(kl_div),
            'entropy': float(mean_entropy),
            'mean_ratio': float(jnp.mean(ratio)),
            'clip_fraction': float(jnp.mean(jnp.abs(ratio - 1.0) > self.clip_ratio))
        }
        
        return weighted_loss, metrics

    def train_on_batch(
        self,
        obs_batch: jnp.ndarray,
        action_batch: jnp.ndarray,
        old_log_prob_batch: jnp.ndarray,
        advantage_batch: jnp.ndarray,
        return_batch: jnp.ndarray,
        cohort_weight: float = 1.0
    ) -> Dict[str, float]:
        """
        Train on a single batch using JAX gradient computation
        
        Uses jax.value_and_grad for proper automatic differentiation
        """
        # Convert to float32
        obs_batch = jnp.array(obs_batch, dtype=jnp.float32)
        action_batch = jnp.array(action_batch, dtype=jnp.int32)
        old_log_prob_batch = jnp.array(old_log_prob_batch, dtype=jnp.float32)
        advantage_batch = jnp.array(advantage_batch, dtype=jnp.float32)
        return_batch = jnp.array(return_batch, dtype=jnp.float32)
        
        # Get current trainable variables as list of JAX arrays
        trainable_vars = [var.value for var in self.agent.trainable_variables]
        
        # Define PURE loss function that only returns loss value (no metrics)
        def loss_fn(vars_list):
            # Temporarily assign new values to model variables
            for var, new_val in zip(self.agent.trainable_variables, vars_list):
                var.assign(new_val)
            
            # Forward pass
            outputs = self.agent(obs_batch, training=True)
            logits = outputs['logits']
            values = jnp.squeeze(outputs['value'], axis=-1)

            # Current log probs
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            current_log_probs = jnp.take_along_axis(
                log_probs, 
                jnp.expand_dims(action_batch, axis=1), 
                axis=1
            )
            current_log_probs = jnp.squeeze(current_log_probs, axis=1)

            # PPO clipped objective
            ratio = jnp.exp(current_log_probs - old_log_prob_batch)
            clipped_ratio = jnp.clip(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)

            policy_loss = -jnp.mean(
                jnp.minimum(ratio * advantage_batch, clipped_ratio * advantage_batch)
            )

            # Value loss
            value_loss = jnp.mean(jnp.square(values - return_batch))

            # KL divergence
            kl_div = jnp.mean(old_log_prob_batch - current_log_probs)

            # Entropy
            probs = jax.nn.softmax(logits, axis=-1)
            entropy = -jnp.sum(probs * log_probs, axis=-1)
            mean_entropy = jnp.mean(entropy)

            # Total loss
            total_loss = (
                policy_loss +
                self.value_coef * value_loss +
                self.kl_coef * jnp.abs(kl_div) -
                self.entropy_coef * mean_entropy
            )

            # Weight by cohort advantage
            weighted_loss = total_loss * jnp.abs(cohort_weight)
            
            return weighted_loss
        
        # Compute gradients using JAX (loss_fn only returns scalar loss)
        loss_value, grads = jax.value_and_grad(loss_fn)(trainable_vars)
        
        # Restore original variables
        for var, val in zip(self.agent.trainable_variables, trainable_vars):
            var.assign(val)
        
        # NOW compute metrics AFTER gradient computation (outside traced function)
        # This forward pass is NOT traced, so we can convert to Python floats
        _, metrics = self.compute_ppo_loss(
            obs_batch,
            action_batch,
            old_log_prob_batch,
            advantage_batch,
            return_batch,
            cohort_weight
        )
        
        # Compute gradient norm
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in grads))
        metrics['grad_norm'] = float(grad_norm)  # This is safe now, not inside traced function
        
        # Clip gradients by global norm if needed
        if self.max_grad_norm > 0 and grad_norm > self.max_grad_norm:
            scale = self.max_grad_norm / grad_norm
            grads = [g * scale for g in grads]
            metrics['grad_norm'] = float(self.max_grad_norm)
        
        # Apply gradients using Keras optimizer
        self.optimizer.apply_gradients(zip(grads, self.agent.trainable_variables))
        
        return metrics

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
            'clip_fraction': 0.0,
            'grad_norm': 0.0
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

                # Train on this batch
                metrics = self.train_on_batch(
                    obs_batch,
                    action_batch,
                    old_log_prob_batch,
                    advantage_batch,
                    return_batch,
                    cohort_weight=cohort_advantage_weight
                )

                # Accumulate metrics
                for key, val in metrics.items():
                    total_metrics[key] += val
                update_count += 1

        # Average metrics
        avg_metrics = {f'mean_{k}': v / update_count for k, v in total_metrics.items()}
        
        # Add gradient norm tracking if available
        if 'grad_norm' in total_metrics:
            avg_metrics['mean_grad_norm'] = total_metrics['grad_norm'] / update_count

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

        print(f"\nStarting GRPO training for {num_iterations} iterations...")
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
        """Log metrics to console and W&B"""
        print(f"\n[Iter {metrics['iteration']}] Steps: {metrics['total_steps']}")
        print(f"  Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f} | Max: {metrics['max_reward']:.2f}")
        print(f"  Soups: {metrics['mean_soups']:.2f} | Max: {metrics['max_soups']}")
        print(f"  Policy: {metrics['mean_policy_loss']:.4f} | Value: {metrics['mean_value_loss']:.4f}")
        print(f"  KL: {metrics['mean_kl_div']:.4f} | Entropy: {metrics['mean_entropy']:.4f} | Clip: {metrics['mean_clip_fraction']:.3f}")
        
        # Show gradient norm if available
        if 'mean_grad_norm' in metrics:
            print(f"  Grad Norm: {metrics['mean_grad_norm']:.4f}")
        
        print(f"  Diversity: σ={metrics['reward_std']:.2f} | Action H={metrics['action_entropy']:.3f} | Routing H={metrics['routing_entropy']:.3f}")
        
        # Log to W&B
        if self.use_wandb:
            wandb.log(metrics, step=metrics['iteration'])

    def _save_checkpoint(self, save_path: Path, iteration: int):
        """Save model checkpoint"""
        checkpoint_path = save_path / f"checkpoint_{iteration}.keras"
        self.agent.save(checkpoint_path)
        print(f"\n  💾 Saved checkpoint: {checkpoint_path}")
        
        # Log checkpoint to W&B
        if self.use_wandb:
            wandb.save(str(checkpoint_path))
    
    def finish(self):
        """Finish W&B run"""
        if self.use_wandb:
            wandb.finish()
            print("\n✓ Weights & Biases run finished")

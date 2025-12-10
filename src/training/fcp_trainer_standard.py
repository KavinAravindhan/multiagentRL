"""
FCP (Fictitious Co-Play) Trainer - Standard Version with Partner Curriculum
Supports both standard FCP and curriculum-enhanced FCP training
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

from .policy_population import PolicyPopulation
from .fcp_rollout import rollout_fcp_episode, compute_discounted_returns, analyze_episode_diversity
from .partner_curriculum import PartnerDifficultyCurriculum


class FCPTrainerStandard:
    """
    Standard FCP Trainer with Optional Partner Difficulty Curriculum
    
    Algorithm:
    1. Maintain population of past policies
    2. Each iteration: sample partners based on curriculum stage
    3. Rollout episodes: ego + partner (no perturbations)
    4. Update ego with PPO
    5. Periodically add ego to population
    6. (Optional) Advance curriculum based on performance
    """
    
    def __init__(
        self,
        agent,
        env,
        learning_rate: float = 3e-4,
        population_size: int = 10,
        add_to_population_every: int = 10,
        num_episodes_per_iter: int = 16,
        use_curriculum: bool = False,
        curriculum_window_size: int = 10,
        curriculum_metric: str = "mean_reward",
        clip_ratio: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 2.0,
        num_ppo_epochs: int = 3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        use_wandb: bool = False,
        wandb_project: str = "marl-fcp",
        wandb_run_name: Optional[str] = None
    ):
        self.agent = agent
        self.env = env
        self.num_episodes_per_iter = num_episodes_per_iter
        self.add_to_population_every = add_to_population_every
        
        # PPO hyperparameters
        self.clip_ratio = clip_ratio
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
        
        # Policy population
        self.population = PolicyPopulation(
            max_size=population_size,
            selection_strategy="prioritized",
            agent_template=agent,
            obs_shape=(4, 5, 30)
        )
        
        # Curriculum learning
        self.use_curriculum = use_curriculum
        if self.use_curriculum:
            self.curriculum = PartnerDifficultyCurriculum(
                num_stages=5,
                advancement_metric=curriculum_metric,
                window_size=curriculum_window_size,
                min_population_size=3,
                verbose=True
            )
            print("✓ Partner Difficulty Curriculum enabled")
        else:
            self.curriculum = None
            print("✓ No curriculum (fixed difficulty)")
        
        # Setup optimizer
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        # Initialize
        dummy_obs = jnp.zeros((1, 4, 5, 30))
        _ = self.agent(dummy_obs)
        self.optimizer.build(self.agent.trainable_variables)
        
        # W&B
        self.use_wandb = use_wandb
        if self.use_wandb:
            config = {
                "algorithm": "FCP-Standard",
                "diversity_method": "Partner Curriculum" if use_curriculum else "None",
                "learning_rate": learning_rate,
                "population_size": population_size,
                "add_to_population_every": add_to_population_every,
                "num_episodes_per_iter": num_episodes_per_iter,
                "use_curriculum": use_curriculum,
                "clip_ratio": clip_ratio,
                "entropy_coef": entropy_coef,
                "value_coef": value_coef,
                "max_grad_norm": max_grad_norm,
                "num_ppo_epochs": num_ppo_epochs,
                "gamma": gamma,
                "gae_lambda": gae_lambda,
            }
            
            if use_curriculum:
                config["curriculum_window_size"] = curriculum_window_size
                config["curriculum_metric"] = curriculum_metric
            
            wandb.init(
                project=wandb_project,
                name=wandb_run_name,
                config=config
            )
            print("✓ Weights & Biases initialized")
    
    def compute_gae(self, rewards: List[float], values: List[float]) -> tuple:
        """Compute Generalized Advantage Estimation"""
        advantages = []
        gae = 0.0
        
        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t < len(rewards) - 1 else 0.0
            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
        
        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns
    
    def train_on_batch(
        self,
        obs_batch: jnp.ndarray,
        action_batch: jnp.ndarray,
        old_log_prob_batch: jnp.ndarray,
        advantage_batch: jnp.ndarray,
        return_batch: jnp.ndarray
    ) -> Dict[str, float]:
        """Train on a single batch using JAX gradients"""
        
        # Convert to float32
        obs_batch = jnp.array(obs_batch, dtype=jnp.float32)
        action_batch = jnp.array(action_batch, dtype=jnp.int32)
        old_log_prob_batch = jnp.array(old_log_prob_batch, dtype=jnp.float32)
        advantage_batch = jnp.array(advantage_batch, dtype=jnp.float32)
        return_batch = jnp.array(return_batch, dtype=jnp.float32)
        
        trainable_vars = [var.value for var in self.agent.trainable_variables]
        
        def loss_fn(vars_list):
            # Assign new values
            for var, new_val in zip(self.agent.trainable_variables, vars_list):
                var.assign(new_val)
            
            # Forward pass
            outputs = self.agent(obs_batch, training=True)
            logits = outputs['logits']
            values = jnp.squeeze(outputs['value'], axis=-1)
            
            # Log probs
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            current_log_probs = jnp.take_along_axis(
                log_probs, jnp.expand_dims(action_batch, axis=1), axis=1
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
            
            # Entropy
            probs = jax.nn.softmax(logits, axis=-1)
            entropy = -jnp.sum(probs * log_probs, axis=-1)
            mean_entropy = jnp.mean(entropy)
            
            # Total loss
            total_loss = (
                policy_loss +
                self.value_coef * value_loss -
                self.entropy_coef * mean_entropy
            )
            
            return total_loss
        
        # Compute gradients
        loss_value, grads = jax.value_and_grad(loss_fn)(trainable_vars)
        
        # Restore original variables
        for var, val in zip(self.agent.trainable_variables, trainable_vars):
            var.assign(val)
        
        # Compute metrics (outside traced function)
        outputs = self.agent(obs_batch, training=True)
        logits = outputs['logits']
        values = jnp.squeeze(outputs['value'], axis=-1)
        
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        current_log_probs = jnp.take_along_axis(
            log_probs, jnp.expand_dims(action_batch, axis=1), axis=1
        )
        current_log_probs = jnp.squeeze(current_log_probs, axis=1)
        
        ratio = jnp.exp(current_log_probs - old_log_prob_batch)
        
        metrics = {
            'policy_loss': float(-jnp.mean(jnp.minimum(
                ratio * advantage_batch,
                jnp.clip(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantage_batch
            ))),
            'value_loss': float(jnp.mean(jnp.square(values - return_batch))),
            'entropy': float(jnp.mean(-jnp.sum(
                jax.nn.softmax(logits, axis=-1) * log_probs, axis=-1
            ))),
            'mean_ratio': float(jnp.mean(ratio)),
            'clip_fraction': float(jnp.mean(jnp.abs(ratio - 1.0) > self.clip_ratio))
        }
        
        # Gradient clipping
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in grads))
        metrics['grad_norm'] = float(grad_norm)
        
        if self.max_grad_norm > 0 and grad_norm > self.max_grad_norm:
            scale = self.max_grad_norm / grad_norm
            grads = [g * scale for g in grads]
        
        # Apply gradients
        self.optimizer.apply_gradients(zip(grads, self.agent.trainable_variables))
        
        return metrics
    
    def train_step(
        self,
        key: jr.PRNGKey,
        num_episode_steps: int = 100
    ) -> Dict[str, Any]:
        """Execute one FCP training iteration with optional curriculum"""
        
        # Phase 1: Determine partner selection based on curriculum
        population_size = len(self.population.population)
        
        if self.use_curriculum:
            partner_config = self.curriculum.get_partner_config()
            num_self_play = self.curriculum.get_num_self_play_episodes(self.num_episodes_per_iter)
            num_partner = self.curriculum.get_num_partner_episodes(self.num_episodes_per_iter)
            partner_strategy = self.curriculum.get_partner_strategy()
        else:
            # No curriculum: use all partners with prioritized sampling
            num_self_play = 0
            num_partner = self.num_episodes_per_iter
            partner_strategy = "prioritized"
        
        # Phase 2: Sample partners from population
        episodes = []
        partner_ids = []
        
        if population_size > 0 and num_partner > 0:
            key, key_partners = jr.split(key)
            
            # Sample partners with curriculum-guided strategy
            num_to_sample = min(num_partner, population_size)
            
            sampled_partners = self.population.sample_partners(
                num_partners=num_to_sample,
                key=key_partners,
                strategy=partner_strategy  # Curriculum-guided
            )
            
            # Build partner list: self-play first, then partners
            partner_policies = [None] * num_self_play + sampled_partners
            
            # Fill remaining with self-play if needed
            while len(partner_policies) < self.num_episodes_per_iter:
                partner_policies.append(None)
            
            # Print curriculum status
            if self.use_curriculum:
                stage_info = self.curriculum.get_stage_info()
                print(f"  🎓 Stage {stage_info['current_stage']}: {stage_info['stage_name']}")
                print(f"     Self-play: {num_self_play}/{self.num_episodes_per_iter} | "
                      f"Partners: {len(sampled_partners)} ({partner_strategy})")
            else:
                print(f"  📊 Partners: {len(sampled_partners)}/{self.num_episodes_per_iter}")
        
        else:
            # No population or all self-play stage
            partner_policies = [None] * self.num_episodes_per_iter
            
            if self.use_curriculum:
                print(f"  🎓 Curriculum Stage 0: Bootstrap (Self-Play)")
            else:
                print(f"  🔄 Bootstrap: using self-play (population empty)")
        
        # Phase 3: Rollout episodes
        for ep_idx in range(self.num_episodes_per_iter):
            key, key_ep = jr.split(key)
            
            # Load partner (or use self)
            if partner_policies[ep_idx] is not None:
                partner_agent = self.population.load_policy(partner_policies[ep_idx])
                partner_ids.append(partner_policies[ep_idx]['id'])
            else:
                partner_agent = self.agent
                partner_ids.append(-1)  # Self-play marker
            
            # Randomly assign ego to agent_0 or agent_1
            ego_is_agent_0 = (ep_idx % 2 == 0)
            
            # Rollout episode (NO IOP perturbations)
            trajectory = rollout_fcp_episode(
                ego_agent=self.agent,
                partner_agent=partner_agent,
                env=self.env,
                key=key_ep,
                num_steps=num_episode_steps,
                ego_is_agent_0=ego_is_agent_0
            )
            
            episodes.append(trajectory)
        
        # Phase 4: Compute advantages
        for episode in episodes:
            advantages, returns = self.compute_gae(
                episode['rewards'],
                episode['values']
            )
            episode['advantages'] = advantages
            episode['returns'] = returns
        
        # Phase 5: PPO updates
        total_metrics = {
            'policy_loss': 0.0,
            'value_loss': 0.0,
            'entropy': 0.0,
            'mean_ratio': 0.0,
            'clip_fraction': 0.0,
            'grad_norm': 0.0
        }
        update_count = 0
        
        for epoch in range(self.num_ppo_epochs):
            for episode in episodes:
                # Prepare batch
                obs_batch = jnp.array(episode['observations'], dtype=jnp.float32)
                action_batch = jnp.array(episode['actions'], dtype=jnp.int32)
                old_log_prob_batch = jnp.array(episode['log_probs'], dtype=jnp.float32)
                advantage_batch = jnp.array(episode['advantages'], dtype=jnp.float32)
                return_batch = jnp.array(episode['returns'], dtype=jnp.float32)
                
                # Normalize advantages
                advantage_batch = (advantage_batch - jnp.mean(advantage_batch)) / (jnp.std(advantage_batch) + 1e-8)
                
                # Train
                metrics = self.train_on_batch(
                    obs_batch,
                    action_batch,
                    old_log_prob_batch,
                    advantage_batch,
                    return_batch
                )
                
                for key, val in metrics.items():
                    total_metrics[key] += val
                update_count += 1
        
        # Average metrics
        avg_metrics = {f'mean_{k}': v / update_count for k, v in total_metrics.items()}
        
        # Phase 6: Maybe add current policy to population
        if (self.iteration + 1) % self.add_to_population_every == 0:
            current_metrics = {
                'mean_reward': float(np.mean([ep['total_reward'] for ep in episodes])),
                'mean_soups': float(np.mean([ep['soups_delivered'] for ep in episodes]))
            }
            self.population.add_policy(
                agent=self.agent,
                iteration=self.iteration,
                metrics=current_metrics
            )
        
        # Update counters
        self.iteration += 1
        self.total_steps += sum(ep['episode_length'] for ep in episodes)
        
        # Collect metrics
        rewards = [ep['total_reward'] for ep in episodes]
        soups = [ep['soups_delivered'] for ep in episodes]
        diversity_metrics = analyze_episode_diversity(episodes)
        pop_stats = self.population.get_stats()
        
        # Count self-play episodes
        self_play_count = sum(1 for pid in partner_ids if pid == -1)
        
        metrics = {
            'iteration': self.iteration,
            'total_steps': self.total_steps,
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'max_reward': float(np.max(rewards)),
            'min_reward': float(np.min(rewards)),
            'mean_soups': float(np.mean(soups)),
            'max_soups': int(np.max(soups)),
            'mean_episode_length': float(np.mean([ep['episode_length'] for ep in episodes])),
            'population_size': pop_stats['size'],
            'self_play_episodes': self_play_count,
            **avg_metrics,
            **diversity_metrics
        }
        
        # Phase 7: Update curriculum
        if self.use_curriculum:
            advanced = self.curriculum.update(
                metrics=metrics,
                iteration=self.iteration,
                population_size=pop_stats['size']
            )
            
            # Add curriculum metrics for logging
            stage_info = self.curriculum.get_stage_info()
            metrics.update({
                'curriculum/stage': stage_info['current_stage'],
                'curriculum/stage_name': stage_info['stage_name'],
                'curriculum/self_play_prob': stage_info['self_play_prob'],
                'curriculum/partner_strategy': stage_info['partner_strategy'],
                'curriculum/avg_performance': stage_info['avg_recent_performance'],
                'curriculum/threshold_progress': stage_info['threshold_progress'],
                'curriculum/advanced': int(advanced),
            })
        
        return metrics
    
    def train(
        self,
        num_iterations: int,
        episode_steps: int = 100,
        log_interval: int = 10,
        save_interval: int = 100,
        save_dir: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Main training loop"""
        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
        
        key = jr.PRNGKey(42)
        all_metrics = []
        
        print(f"\nStarting FCP training for {num_iterations} iterations...")
        print(f"Episodes per iteration: {self.num_episodes_per_iter}")
        print(f"Population size: {self.population.max_size}")
        print(f"Add to population every: {self.add_to_population_every} iterations")
        print(f"Learning rate: {self.learning_rate}, Clip ratio: {self.clip_ratio}")
        if self.use_curriculum:
            print(f"Curriculum: Partner Difficulty (5 stages)")
        else:
            print(f"Curriculum: None (fixed difficulty)")
        print()
        
        for iteration in tqdm(range(num_iterations), desc="FCP Training"):
            key, key_iter = jr.split(key)
            
            metrics = self.train_step(
                key=key_iter,
                num_episode_steps=episode_steps
            )
            
            all_metrics.append(metrics)
            
            if (iteration + 1) % log_interval == 0:
                self._log_metrics(metrics)
            
            if save_dir and (iteration + 1) % save_interval == 0:
                self._save_checkpoint(save_path, iteration + 1)
        
        print(f"\n{'='*80}")
        print("FCP Training completed!")
        print(f"{'='*80}\n")
        self._log_metrics(metrics)
        
        return all_metrics
    
    def _log_metrics(self, metrics: Dict[str, Any]):
        """Log metrics to console and W&B"""
        # Console output
        if self.use_curriculum:
            stage_info = f" | Stage: {metrics['curriculum/stage']}"
        else:
            stage_info = ""
        
        print(f"\n[Iter {metrics['iteration']}] Steps: {metrics['total_steps']} | "
              f"Pop: {metrics['population_size']}{stage_info}")
        print(f"  Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f} | "
              f"Max: {metrics['max_reward']:.2f}")
        print(f"  Soups: {metrics['mean_soups']:.2f} | Max: {metrics['max_soups']}")
        print(f"  Policy: {metrics['mean_policy_loss']:.4f} | "
              f"Value: {metrics['mean_value_loss']:.4f}")
        print(f"  Entropy: {metrics['mean_entropy']:.4f} | "
              f"Clip: {metrics['mean_clip_fraction']:.3f}")
        print(f"  Diversity: Reward σ={metrics['reward_std']:.2f} | "
              f"Ego H={metrics['ego_action_entropy']:.3f} | "
              f"Partner H={metrics['partner_action_entropy']:.3f}")
        
        if self.use_curriculum:
            print(f"  Curriculum: {metrics['curriculum/stage_name']} | "
                  f"Progress: {metrics['curriculum/threshold_progress']:.1%}")
        
        # W&B logging
        if self.use_wandb:
            wandb_metrics = {
                # Performance metrics
                'performance/mean_reward': metrics['mean_reward'],
                'performance/std_reward': metrics['std_reward'],
                'performance/max_reward': metrics['max_reward'],
                'performance/min_reward': metrics['min_reward'],
                'performance/mean_soups': metrics['mean_soups'],
                'performance/max_soups': metrics['max_soups'],
                
                # Training metrics
                'training/policy_loss': metrics['mean_policy_loss'],
                'training/value_loss': metrics['mean_value_loss'],
                'training/entropy': metrics['mean_entropy'],
                'training/clip_fraction': metrics['mean_clip_fraction'],
                'training/mean_ratio': metrics['mean_mean_ratio'],
                'training/grad_norm': metrics['mean_grad_norm'],
                
                # Population metrics
                'population/size': metrics['population_size'],
                'population/self_play_episodes': metrics['self_play_episodes'],
                
                # Diversity metrics
                'diversity/reward_std': metrics['reward_std'],
                'diversity/reward_range': metrics['reward_range'],
                'diversity/ego_action_entropy': metrics['ego_action_entropy'],
                'diversity/partner_action_entropy': metrics['partner_action_entropy'],
                
                # System metrics
                'system/iteration': metrics['iteration'],
                'system/total_steps': metrics['total_steps'],
                'system/mean_episode_length': metrics['mean_episode_length'],
            }
            
            # Add curriculum metrics if enabled
            if self.use_curriculum:
                wandb_metrics.update({
                    'curriculum/stage': metrics['curriculum/stage'],
                    'curriculum/self_play_prob': metrics['curriculum/self_play_prob'],
                    'curriculum/avg_performance': metrics['curriculum/avg_performance'],
                    'curriculum/threshold_progress': metrics['curriculum/threshold_progress'],
                    'curriculum/advanced': metrics['curriculum/advanced'],
                })
            
            wandb.log(wandb_metrics, step=metrics['iteration'])
            print("  📊 Logged to W&B")
    
    def _save_checkpoint(self, save_path: Path, iteration: int):
        """Save checkpoint"""
        checkpoint_path = save_path / f"fcp_checkpoint_{iteration}.keras"
        self.agent.save(checkpoint_path)
        print(f"\n  💾 Saved checkpoint: {checkpoint_path}")
        
        if self.use_wandb:
            wandb.save(str(checkpoint_path))
    
    def finish(self):
        """Finish training"""
        if self.use_wandb:
            wandb.finish()
            print("\n✓ Weights & Biases run finished")
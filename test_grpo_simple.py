"""
Test GRPO Simple Trainer with Overcooked V2
"""

import os
os.environ['KERAS_BACKEND'] = 'jax'

import jax.random as jr
import numpy as np

from src.models.overcooked_v2_agent import OvercookedV2Agent
from src.utils.mock_overcooked_v2 import make_mock_env
from src.training.grpo_simple import GRPOSimpleTrainer

print("\n" + "="*80)
print("Testing GRPO Simple Trainer")
print("="*80)

# Create environment and agent
print("\n1. Creating environment and agent...")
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

print(f"✓ Agent initialized with {sum(np.prod(p.shape) for p in agent.trainable_variables):,} parameters")

# Create trainer
print("\n2. Creating GRPO trainer...")
trainer = GRPOSimpleTrainer(
    agent=agent,
    env=env,
    learning_rate=3e-4,
    num_cohorts=2,
    top_k=1,
    num_ppo_epochs=2,
    clip_ratio=0.2,
    kl_coef=0.1,
    entropy_coef=0.01,
    value_coef=0.5,
    max_grad_norm=0.5
)

print("✓ Trainer initialized")

# Run 3 training iterations
print("\n3. Running 3 training iterations...")
metrics_history = trainer.train(
    num_iterations=3,
    episode_steps=20,
    log_interval=1
)

print("\n" + "="*80)
print("✅ GRPO Simple Trainer test passed!")
print("="*80)

print("\nFinal iteration metrics:")
final_metrics = metrics_history[-1]
for key in ['mean_reward', 'mean_soups', 'mean_policy_loss', 'mean_clip_fraction']:
    if key in final_metrics:
        print(f"  {key}: {final_metrics[key]:.4f}")

print("\n✓ All tests passed successfully!")
print("\nNote: This trainer uses a simple parameter update approach.")
print("For production use, consider implementing proper gradient computation.")

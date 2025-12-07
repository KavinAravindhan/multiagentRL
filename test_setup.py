#!/usr/bin/env python3
"""
Quick test to verify setup and run a minimal training iteration
"""

import os
os.environ['KERAS_BACKEND'] = 'jax'

import jax.random as jr

from src.models.overcooked_v2_agent import OvercookedV2Agent
from src.utils.mock_overcooked_v2 import make_mock_env
from src.training.grpo_trainer import GRPOTrainer


def test_environment():
    """Test mock environment"""
    print("=" * 60)
    print("Testing Mock Overcooked V2 Environment")
    print("=" * 60)

    env = make_mock_env(max_steps=50)
    key = jr.PRNGKey(42)

    # Reset
    obs, state = env.reset(key)
    print(f"✓ Reset successful")
    print(f"  Observation shape: {obs['agent_0'].shape}")
    print(f"  Agents: {env.agents}")
    print(f"  Action space: {env.num_actions}")

    # Run a few steps
    total_reward = 0
    for _ in range(5):
        key, key_step = jr.split(key)
        actions = {
            'agent_0': int(jr.choice(key_step, 6)),
            'agent_1': int(jr.choice(jr.split(key_step)[1], 6))
        }
        obs, state, rewards, dones, infos = env.step(key_step, state, actions)
        total_reward += rewards['agent_0']

    print(f"✓ Environment steps successful")
    print(f"  Total reward: {total_reward:.2f}")
    print()


def test_agent():
    """Test agent model"""
    print("=" * 60)
    print("Testing OvercookedV2Agent")
    print("=" * 60)

    agent = OvercookedV2Agent(
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=128,
        moe_num_experts=4,
        gru_hidden_dim=256
    )

    # Build model
    key = jr.PRNGKey(42)
    batch_size = 4
    obs = jr.normal(key, (batch_size, 4, 5, 30))

    # Forward pass
    outputs = agent(obs, training=True, key=key)

    print(f"✓ Agent forward pass successful")
    print(f"  Actions shape: {outputs['actions'].shape}")
    print(f"  Logits shape: {outputs['logits'].shape}")
    print(f"  Value shape: {outputs['value'].shape}")
    print(f"  Hidden shape: {outputs['hidden'].shape}")
    print(f"  Routing weights shape: {outputs['routing_weights'].shape}")

    # Count parameters
    import numpy as np
    total_params = sum(np.prod(p.shape) for p in agent.trainable_variables)
    print(f"  Total parameters: {total_params:,}")
    print()


def test_training():
    """Test training iteration"""
    print("=" * 60)
    print("Testing GRPO Training")
    print("=" * 60)

    # Create environment and agent
    env = make_mock_env(max_steps=30)
    agent = OvercookedV2Agent(
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=64,  # Smaller for quick test
        moe_num_experts=4,
        gru_hidden_dim=128
    )

    # Build agent
    key = jr.PRNGKey(42)
    dummy_obs = jr.normal(key, (1, 4, 5, 30))
    _ = agent(dummy_obs, key=key)

    # Create trainer
    trainer = GRPOTrainer(
        agent=agent,
        env=env,
        learning_rate=3e-4,
        num_cohorts=4,  # Small for quick test
        top_k=2
    )

    print(f"✓ Trainer initialized")
    print(f"  Num cohorts: {trainer.num_cohorts}")
    print(f"  Top-K: {trainer.top_k}")

    # Run 2 training iterations
    print(f"\nRunning 2 training iterations...")
    for i in range(2):
        key, key_iter = jr.split(key)
        metrics = trainer.train_step(
            key=key_iter,
            num_episode_steps=30,
            use_expert_perturbation=True
        )

        print(f"\n  Iteration {i + 1}:")
        print(f"    Mean reward: {metrics['mean_reward']:.2f}")
        print(f"    Mean soups: {metrics['mean_soups']:.2f}")
        print(f"    Reward std: {metrics['reward_std']:.2f}")
        print(f"    Action entropy: {metrics['action_entropy']:.3f}")

    print(f"\n✓ Training iterations successful")
    print()


def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("IOP Framework Setup Test")
    print("=" * 60 + "\n")

    try:
        test_environment()
        test_agent()
        test_training()

        print("=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
        print("\nSetup is ready. You can now run:")
        print("  python train_iop.py --num_iterations 100")
        print()

    except Exception as e:
        print(f"\n✗ Test failed with error:")
        print(f"  {e}")
        import traceback
        traceback.print_exc()
        print()


if __name__ == '__main__':
    main()

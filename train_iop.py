#!/usr/bin/env python3
"""
Main training script for Internal Other-Play on Overcooked V2

Experiment: Zero-shot coordination learning through internal diversity
"""

import os
os.environ['KERAS_BACKEND'] = 'jax'

import argparse
import json
from pathlib import Path
import jax.random as jr

from src.models.overcooked_v2_agent import OvercookedV2Agent
from src.utils.mock_overcooked_v2 import make_mock_env
from src.training.grpo_trainer import GRPOTrainer
from src.utils.logger import ExperimentLogger


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train IOP agent on Overcooked V2'
    )

    # Environment
    parser.add_argument('--layout', type=str, default='cramped_room',
                        help='Overcooked V2 layout')
    parser.add_argument('--max_steps', type=int, default=400,
                        help='Max steps per episode')

    # Agent architecture
    parser.add_argument('--encoder_dim', type=int, default=128,
                        help='Encoder output dimension')
    parser.add_argument('--moe_num_experts', type=int, default=4,
                        help='Number of MoE experts')
    parser.add_argument('--moe_hidden_dim', type=int, default=256,
                        help='MoE expert hidden dimension')
    parser.add_argument('--moe_temperature', type=float, default=0.5,
                        help='MoE routing temperature')
    parser.add_argument('--gru_hidden_dim', type=int, default=256,
                        help='GRU hidden state dimension')
    parser.add_argument('--action_temperature', type=float, default=1.0,
                        help='Gumbel-Softmax temperature')

    # GRPO hyperparameters
    parser.add_argument('--learning_rate', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--num_cohorts', type=int, default=8,
                        help='Number of IOP cohorts (K)')
    parser.add_argument('--top_k', type=int, default=4,
                        help='Number of top cohorts for learning')
    parser.add_argument('--clip_ratio', type=float, default=0.2,
                        help='PPO clip ratio')
    parser.add_argument('--kl_coef', type=float, default=0.1,
                        help='KL divergence coefficient')
    parser.add_argument('--entropy_coef', type=float, default=0.01,
                        help='Entropy bonus coefficient')
    parser.add_argument('--value_coef', type=float, default=0.5,
                        help='Value loss coefficient')

    # Training
    parser.add_argument('--num_iterations', type=int, default=5000,
                        help='Number of training iterations')
    parser.add_argument('--episode_steps', type=int, default=100,
                        help='Steps per episode during training')
    parser.add_argument('--log_interval', type=int, default=50,
                        help='Log every N iterations')
    parser.add_argument('--save_interval', type=int, default=500,
                        help='Save checkpoint every N iterations')

    # IOP settings
    parser.add_argument('--use_expert_perturbation', action='store_true',
                        help='Use MoE-aligned perturbations')
    parser.add_argument('--no_expert_perturbation', dest='use_expert_perturbation',
                        action='store_false')
    parser.set_defaults(use_expert_perturbation=True)

    # Experiment
    parser.add_argument('--experiment_name', type=str, default='iop_v2_baseline',
                        help='Experiment name for logging')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Log directory')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Checkpoint directory')

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 80)
    print("Internal Other-Play for Overcooked V2")
    print("=" * 80)
    print(f"\nExperiment: {args.experiment_name}")
    print(f"Layout: {args.layout}")
    print(f"Iterations: {args.num_iterations}")
    print(f"Cohorts: {args.num_cohorts} (Top-{args.top_k})")
    print(f"Expert perturbation: {args.use_expert_perturbation}")
    print()

    # Create logger
    logger = ExperimentLogger(
        log_dir=args.log_dir,
        experiment_name=args.experiment_name
    )

    # Save configuration
    config = vars(args)
    config_file = logger.run_dir / 'config.json'
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to: {config_file}")

    # Create environment
    print(f"\nCreating environment: {args.layout}")
    env = make_mock_env(
        layout=args.layout,
        max_steps=args.max_steps
    )
    print(f"  Observation shape: {env.grid_height}x{env.grid_width}x{env.num_channels}")
    print(f"  Action space: {env.num_actions}")
    print(f"  Agents: {env.agents}")

    # Create agent
    print(f"\nCreating agent...")
    agent = OvercookedV2Agent(
        obs_shape=(env.grid_height, env.grid_width, env.num_channels),
        num_actions=env.num_actions,
        encoder_dim=args.encoder_dim,
        moe_num_experts=args.moe_num_experts,
        moe_hidden_dim=args.moe_hidden_dim,
        moe_temperature=args.moe_temperature,
        gru_hidden_dim=args.gru_hidden_dim,
        action_temperature=args.action_temperature
    )

    # Build model (required for Keras)
    key = jr.PRNGKey(42)
    dummy_obs = jr.normal(key, (1, env.grid_height, env.grid_width, env.num_channels))
    _ = agent(dummy_obs, key=key)

    print(f"  Encoder dim: {args.encoder_dim}")
    print(f"  MoE experts: {args.moe_num_experts}")
    print(f"  GRU hidden: {args.gru_hidden_dim}")

    # Count parameters
    import numpy as np
    total_params = sum(np.prod(p.shape) for p in agent.trainable_variables)
    print(f"  Total parameters: {total_params:,}")

    # Create trainer
    print(f"\nCreating GRPO trainer...")
    trainer = GRPOTrainer(
        agent=agent,
        env=env,
        learning_rate=args.learning_rate,
        num_cohorts=args.num_cohorts,
        top_k=args.top_k,
        clip_ratio=args.clip_ratio,
        kl_coef=args.kl_coef,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef
    )

    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Clip ratio: {args.clip_ratio}")
    print(f"  KL coef: {args.kl_coef}")
    print(f"  Entropy coef: {args.entropy_coef}")

    # Training
    print(f"\n{'=' * 80}")
    print("Starting training...")
    print(f"{'=' * 80}\n")

    save_dir = Path(args.save_dir) / args.experiment_name
    save_dir.mkdir(parents=True, exist_ok=True)

    metrics_history = trainer.train(
        num_iterations=args.num_iterations,
        episode_steps=args.episode_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        save_dir=str(save_dir),
        use_expert_perturbation=args.use_expert_perturbation
    )

    # Log all metrics
    for metrics in metrics_history:
        logger.log_metrics(metrics)

    # Generate plots
    print(f"\n{'=' * 80}")
    print("Generating plots...")
    print(f"{'=' * 80}\n")

    logger.plot_training_curves(metrics_history)
    logger.plot_expert_usage(metrics_history)

    # Save summary
    final_metrics = metrics_history[-1]
    summary = {
        'experiment_name': args.experiment_name,
        'total_iterations': args.num_iterations,
        'total_steps': final_metrics['total_steps'],
        'final_mean_reward': final_metrics['mean_reward'],
        'final_max_reward': final_metrics['max_reward'],
        'final_mean_soups': final_metrics['mean_soups'],
        'final_max_soups': final_metrics['max_soups'],
        'final_diversity': {
            'reward_std': final_metrics['reward_std'],
            'action_entropy': final_metrics['action_entropy'],
            'routing_entropy': final_metrics['routing_entropy']
        },
        'config': config
    }

    logger.save_summary(summary)

    print(f"\n{'=' * 80}")
    print("Training completed!")
    print(f"{'=' * 80}\n")
    print(f"Final Results:")
    print(f"  Mean reward: {final_metrics['mean_reward']:.2f}")
    print(f"  Max reward: {final_metrics['max_reward']:.2f}")
    print(f"  Mean soups: {final_metrics['mean_soups']:.2f}")
    print(f"  Max soups: {final_metrics['max_soups']}")
    print(f"\nLogs saved to: {logger.run_dir}")
    print(f"Checkpoints saved to: {save_dir}")


if __name__ == '__main__':
    main()

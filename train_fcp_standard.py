"""
Train FCP (Standard) on Overcooked V2 - NO IOP
"""

import os
os.environ['KERAS_BACKEND'] = 'jax'

import jax.random as jr
import numpy as np
import argparse
from datetime import datetime

from src.models.overcooked_v2_agent import OvercookedV2Agent
from src.utils.mock_overcooked_v2 import make_mock_env
from src.training.fcp_trainer_standard import FCPTrainerStandard


def main():
    parser = argparse.ArgumentParser(description='Train FCP-Standard on Overcooked V2')
    
    # Training parameters
    parser.add_argument('--num_iterations', type=int, default=100, help='Number of training iterations')
    parser.add_argument('--episode_steps', type=int, default=100, help='Steps per episode')
    parser.add_argument('--num_episodes_per_iter', type=int, default=16, help='Episodes per iteration')
    parser.add_argument('--learning_rate', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--num_ppo_epochs', type=int, default=3, help='PPO epochs per iteration')
    
    # FCP-specific
    parser.add_argument('--population_size', type=int, default=10, help='Max population size')
    parser.add_argument('--add_to_population_every', type=int, default=10, help='Add policy every N iterations')
    
    # Model parameters
    parser.add_argument('--encoder_dim', type=int, default=128, help='Encoder dimension')
    parser.add_argument('--gru_hidden_dim', type=int, default=256, help='GRU hidden dimension')
    parser.add_argument('--num_experts', type=int, default=4, help='Number of MoE experts')
    
    # Logging
    parser.add_argument('--log_interval', type=int, default=10, help='Log every N iterations')
    parser.add_argument('--save_interval', type=int, default=50, help='Save checkpoint every N iterations')
    parser.add_argument('--save_dir', type=str, default='checkpoints_fcp_standard', help='Directory to save checkpoints')
    
    # W&B
    parser.add_argument('--use_wandb', action='store_true', help='Use Weights & Biases')
    parser.add_argument('--wandb_project', type=str, default='marl-fcp', help='W&B project name')
    parser.add_argument('--wandb_run_name', type=str, default=None, help='W&B run name')
    
    #curriculum
    parser.add_argument('--use_curriculum', action='store_true',
                        help='Enable partner difficulty curriculum')
    parser.add_argument('--curriculum_window_size', type=int, default=10,
                        help='Window size for curriculum advancement')
    parser.add_argument('--curriculum_metric', type=str, default='mean_reward',
                        choices=['mean_reward', 'mean_soups'],
                        help='Metric for curriculum advancement')
    
    args = parser.parse_args()
    
    if args.wandb_run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.wandb_run_name = f"fcp_standard_pop{args.population_size}_{timestamp}"
    
    print("\n" + "="*80)
    print("FCP (Standard) Training for Overcooked V2")
    print("NO Internal Other-Play (IOP) perturbations")
    print("="*80)
    
    # Create environment
    print("\n1. Creating environment...")
    env = make_mock_env(max_steps=args.episode_steps)
    print(f"✓ Environment created")
    
    # Create agent
    print("\n2. Creating agent...")
    agent = OvercookedV2Agent(
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=args.encoder_dim,
        moe_num_experts=args.num_experts,
        gru_hidden_dim=args.gru_hidden_dim
    )
    
    key = jr.PRNGKey(42)
    dummy_obs = jr.normal(key, (1, 4, 5, 30))
    _ = agent(dummy_obs, key=key)
    
    num_params = sum(np.prod(p.shape) for p in agent.trainable_variables)
    print(f"✓ Agent created with {num_params:,} parameters")
    
    # Create FCP trainer
    print("\n3. Creating FCP-Standard trainer...")
    trainer = FCPTrainerStandard(
        agent=agent,
        env=env,
        learning_rate=args.learning_rate,
        population_size=args.population_size,
        add_to_population_every=args.add_to_population_every,
        num_episodes_per_iter=args.num_episodes_per_iter,
        num_ppo_epochs=args.num_ppo_epochs,
        use_curriculum=args.use_curriculum,  
        curriculum_window_size=args.curriculum_window_size, 
        curriculum_metric=args.curriculum_metric, 
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name
    )
    print("✓ FCP-Standard Trainer initialized")
    
    # Print config
    print("\n4. Training Configuration:")
    print(f"  - Algorithm: FCP (Standard, NO IOP)")
    print(f"  - Iterations: {args.num_iterations}")
    print(f"  - Episode steps: {args.episode_steps}")
    print(f"  - Episodes per iteration: {args.num_episodes_per_iter}")
    print(f"  - Population size: {args.population_size}")
    print(f"  - Add to population every: {args.add_to_population_every} iterations")
    print(f"  - Learning rate: {args.learning_rate}")
    print(f"  - PPO epochs: {args.num_ppo_epochs}")
    print(f"  - W&B tracking: {args.use_wandb}")
    print(f"  - Curriculum: {'Partner Difficulty' if args.use_curriculum else 'None'}")
    
    # Train
    print("\n5. Starting FCP-Standard training...")
    print("="*80 + "\n")
    
    try:
        metrics_history = trainer.train(
            num_iterations=args.num_iterations,
            episode_steps=args.episode_steps,
            log_interval=args.log_interval,
            save_interval=args.save_interval,
            save_dir=args.save_dir
        )
        
        print("\n" + "="*80)
        print("FCP-Standard Training Complete!")
        print("="*80)
        
        final_metrics = metrics_history[-1]
        print(f"\nFinal Performance:")
        print(f"  - Mean reward: {final_metrics['mean_reward']:.2f}")
        print(f"  - Mean soups: {final_metrics['mean_soups']:.2f}")
        print(f"  - Population size: {final_metrics['population_size']}")
        print(f"  - Total steps: {final_metrics['total_steps']}")
        
        trainer.finish()
        print("\n✓ FCP-Standard training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
        trainer.finish()
    except Exception as e:
        print(f"\n\n❌ Training failed with error: {e}")
        trainer.finish()
        raise


if __name__ == '__main__':
    main()


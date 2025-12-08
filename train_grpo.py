"""
Train GRPO on Overcooked V2 with W&B tracking
"""

import os
os.environ['KERAS_BACKEND'] = 'jax'

import jax.random as jr
import numpy as np
import argparse
from datetime import datetime

from src.models.overcooked_v2_agent import OvercookedV2Agent
from src.utils.mock_overcooked_v2 import make_mock_env
from src.training.grpo_simple import GRPOSimpleTrainer


def main():
    parser = argparse.ArgumentParser(description='Train GRPO on Overcooked V2')
    
    # Training parameters
    parser.add_argument('--num_iterations', type=int, default=100, help='Number of training iterations')
    parser.add_argument('--episode_steps', type=int, default=100, help='Steps per episode')
    parser.add_argument('--num_cohorts', type=int, default=8, help='Number of cohorts')
    parser.add_argument('--top_k', type=int, default=4, help='Top K cohorts to learn from')
    parser.add_argument('--learning_rate', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--num_ppo_epochs', type=int, default=3, help='PPO epochs per iteration')
    
    # Model parameters
    parser.add_argument('--encoder_dim', type=int, default=128, help='Encoder dimension')
    parser.add_argument('--gru_hidden_dim', type=int, default=256, help='GRU hidden dimension')
    parser.add_argument('--num_experts', type=int, default=4, help='Number of MoE experts')
    
    # Logging
    parser.add_argument('--log_interval', type=int, default=10, help='Log every N iterations')
    parser.add_argument('--save_interval', type=int, default=50, help='Save checkpoint every N iterations')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    
    # W&B
    parser.add_argument('--use_wandb', action='store_true', help='Use Weights & Biases')
    parser.add_argument('--wandb_project', type=str, default='marl', help='W&B project name')
    parser.add_argument('--wandb_run_name', type=str, default=None, help='W&B run name')
    
    # Environment
    parser.add_argument('--max_env_steps', type=int, default=100, help='Max steps per episode in environment')
    parser.add_argument('--use_expert_perturbation', action='store_true', default=True, help='Use expert-aligned perturbations')
    
    args = parser.parse_args()
    
    # Generate run name if not provided
    if args.wandb_run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.wandb_run_name = f"grpo_{args.num_cohorts}cohorts_{timestamp}"
    
    print("\n" + "="*80)
    print("GRPO Training for Overcooked V2")
    print("="*80)
    
    # Create environment
    print("\n1. Creating environment...")
    env = make_mock_env(max_steps=args.max_env_steps)
    print(f"✓ Environment created (max_steps={args.max_env_steps})")
    
    # Create agent
    print("\n2. Creating agent...")
    agent = OvercookedV2Agent(
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=args.encoder_dim,
        moe_num_experts=args.num_experts,
        gru_hidden_dim=args.gru_hidden_dim
    )
    
    # Build agent
    key = jr.PRNGKey(42)
    dummy_obs = jr.normal(key, (1, 4, 5, 30))
    _ = agent(dummy_obs, key=key)
    
    num_params = sum(np.prod(p.shape) for p in agent.trainable_variables)
    print(f"✓ Agent created with {num_params:,} parameters")
    print(f"  - Encoder dim: {args.encoder_dim}")
    print(f"  - GRU hidden dim: {args.gru_hidden_dim}")
    print(f"  - MoE experts: {args.num_experts}")
    
    # Create trainer
    print("\n3. Creating GRPO trainer...")
    trainer = GRPOSimpleTrainer(
        agent=agent,
        env=env,
        learning_rate=args.learning_rate,
        num_cohorts=args.num_cohorts,
        top_k=args.top_k,
        num_ppo_epochs=args.num_ppo_epochs,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name
    )
    print("✓ Trainer initialized")
    
    # Print training configuration
    print("\n4. Training Configuration:")
    print(f"  - Iterations: {args.num_iterations}")
    print(f"  - Episode steps: {args.episode_steps}")
    print(f"  - Cohorts: {args.num_cohorts}")
    print(f"  - Top-K: {args.top_k}")
    print(f"  - Learning rate: {args.learning_rate}")
    print(f"  - PPO epochs: {args.num_ppo_epochs}")
    print(f"  - Expert perturbation: {args.use_expert_perturbation}")
    print(f"  - W&B tracking: {args.use_wandb}")
    if args.use_wandb:
        print(f"  - W&B project: {args.wandb_project}")
        print(f"  - W&B run: {args.wandb_run_name}")
    
    # Train
    print("\n5. Starting training...")
    print("="*80 + "\n")
    
    try:
        metrics_history = trainer.train(
            num_iterations=args.num_iterations,
            episode_steps=args.episode_steps,
            log_interval=args.log_interval,
            save_interval=args.save_interval,
            save_dir=args.save_dir,
            use_expert_perturbation=args.use_expert_perturbation
        )
        
        # Print final summary
        print("\n" + "="*80)
        print("Training Complete!")
        print("="*80)
        
        final_metrics = metrics_history[-1]
        print(f"\nFinal Performance:")
        print(f"  - Mean reward: {final_metrics['mean_reward']:.2f}")
        print(f"  - Mean soups: {final_metrics['mean_soups']:.2f}")
        print(f"  - Max reward: {final_metrics['max_reward']:.2f}")
        print(f"  - Max soups: {final_metrics['max_soups']}")
        print(f"  - Total steps: {final_metrics['total_steps']}")
        
        # Finish W&B
        trainer.finish()
        
        print("\n✓ Training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
        trainer.finish()
    except Exception as e:
        print(f"\n\n❌ Training failed with error: {e}")
        trainer.finish()
        raise


if __name__ == '__main__':
    main()

# conda run -n marl python train_grpo.py --use_wandb --num_iterations 50 --episode_steps 50 --num_cohorts 4 --top_k 2 --log_interval 5
# python3 train_grpo.py --use_wandb --num_iterations 50 --episode_steps 50 --num_cohorts 4 --top_k 2 --log_interval 5
# ps aux | grep python
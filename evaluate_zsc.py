"""
Zero-Shot Coordination Evaluation
Tests trained agent with unseen partners
"""

import os
os.environ['KERAS_BACKEND'] = 'jax'

import jax.random as jr
import numpy as np
import keras
from pathlib import Path
import argparse
import json

from src.models.overcooked_v2_agent import OvercookedV2Agent
from src.utils.mock_overcooked_v2 import make_mock_env
from src.training.fcp_rollout import rollout_fcp_episode


def evaluate_with_partner(
    ego_agent,
    partner_agent,
    env,
    num_episodes: int = 50,
    episode_steps: int = 200,
    seed: int = 42
) -> dict:
    """
    Evaluate ego agent with a specific partner
    
    Returns:
        dict: Performance metrics
    """
    key = jr.PRNGKey(seed)
    
    rewards = []
    soups = []
    episode_lengths = []
    
    for ep in range(num_episodes):
        key, key_ep = jr.split(key)
        
        # Alternate which agent is agent_0
        ego_is_agent_0 = (ep % 2 == 0)
        
        trajectory = rollout_fcp_episode(
            ego_agent=ego_agent,
            partner_agent=partner_agent,
            env=env,
            key=key_ep,
            num_steps=episode_steps,
            ego_is_agent_0=ego_is_agent_0
        )
        
        rewards.append(trajectory['total_reward'])
        soups.append(trajectory['soups_delivered'])
        episode_lengths.append(trajectory['episode_length'])
    
    return {
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'mean_soups': float(np.mean(soups)),
        'std_soups': float(np.std(soups)),
        'max_soups': int(np.max(soups)),
        'success_rate': float(np.mean([s > 0 for s in soups])),  # % episodes with ≥1 soup
    }


def cross_play_evaluation(
    agents: list,
    agent_names: list,
    env,
    num_episodes: int = 50,
    episode_steps: int = 200
) -> dict:
    """
    Cross-play evaluation: all pairs of agents
    
    Returns:
        dict: Matrix of performance scores
    """
    n = len(agents)
    results = {}
    
    print(f"\n{'='*80}")
    print("Cross-Play Evaluation")
    print(f"{'='*80}\n")
    
    for i in range(n):
        for j in range(n):
            ego_name = agent_names[i]
            partner_name = agent_names[j]
            pair_name = f"{ego_name}_with_{partner_name}"
            
            print(f"Evaluating: {pair_name}...")
            
            metrics = evaluate_with_partner(
                ego_agent=agents[i],
                partner_agent=agents[j],
                env=env,
                num_episodes=num_episodes,
                episode_steps=episode_steps
            )
            
            results[pair_name] = metrics
            
            print(f"  Mean reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
            print(f"  Mean soups: {metrics['mean_soups']:.2f}")
            print(f"  Success rate: {metrics['success_rate']:.2%}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate Zero-Shot Coordination')
    
    parser.add_argument('--ego_checkpoint', type=str, required=True,
                        help='Path to ego agent checkpoint')
    parser.add_argument('--partner_checkpoints', type=str, nargs='+', required=True,
                        help='Paths to partner agent checkpoints')
    parser.add_argument('--partner_names', type=str, nargs='+',
                        help='Names for partner agents')
    parser.add_argument('--num_episodes', type=int, default=50,
                        help='Episodes per evaluation')
    parser.add_argument('--episode_steps', type=int, default=200,
                        help='Max steps per episode')
    parser.add_argument('--output_file', type=str, default='zsc_results.json',
                        help='Output file for results')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("Zero-Shot Coordination Evaluation")
    print("="*80)
    
    # Create environment
    env = make_mock_env(max_steps=args.episode_steps)
    
    # Load ego agent
    print(f"\nLoading ego agent: {args.ego_checkpoint}")
    ego_agent = keras.models.load_model(args.ego_checkpoint)
    
    # Load partner agents
    partners = []
    partner_names = args.partner_names or [f"partner_{i}" for i in range(len(args.partner_checkpoints))]
    
    for i, ckpt_path in enumerate(args.partner_checkpoints):
        print(f"Loading partner {i+1}: {ckpt_path}")
        partner = keras.models.load_model(ckpt_path)
        partners.append(partner)
    
    # Add self-play as baseline
    all_agents = [ego_agent] + partners
    all_names = ['ego'] + partner_names
    
    # Cross-play evaluation
    results = cross_play_evaluation(
        agents=all_agents,
        agent_names=all_names,
        env=env,
        num_episodes=args.num_episodes,
        episode_steps=args.episode_steps
    )
    
    # Save results
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to {args.output_file}")
    
    # Compute ZSC metrics
    print("\n" + "="*80)
    print("Zero-Shot Coordination Metrics")
    print("="*80 + "\n")
    
    # Self-play performance (baseline)
    self_play_reward = results['ego_with_ego']['mean_reward']
    self_play_soups = results['ego_with_ego']['mean_soups']
    
    # Cross-play performance
    cross_play_rewards = []
    cross_play_soups = []
    
    for partner_name in partner_names:
        pair_name = f"ego_with_{partner_name}"
        cross_play_rewards.append(results[pair_name]['mean_reward'])
        cross_play_soups.append(results[pair_name]['mean_soups'])
    
    avg_cross_play_reward = np.mean(cross_play_rewards)
    avg_cross_play_soups = np.mean(cross_play_soups)
    
    # ZSC Score = Cross-play / Self-play (higher is better)
    zsc_score_reward = avg_cross_play_reward / (self_play_reward + 1e-8)
    zsc_score_soups = avg_cross_play_soups / (self_play_soups + 1e-8)
    
    print(f"Self-play performance:")
    print(f"  Reward: {self_play_reward:.2f}")
    print(f"  Soups: {self_play_soups:.2f}\n")
    
    print(f"Average cross-play performance:")
    print(f"  Reward: {avg_cross_play_reward:.2f}")
    print(f"  Soups: {avg_cross_play_soups:.2f}\n")
    
    print(f"ZSC Score (cross-play / self-play):")
    print(f"  Reward ratio: {zsc_score_reward:.2f}")
    print(f"  Soups ratio: {zsc_score_soups:.2f}\n")
    
    if zsc_score_soups > 0.8:
        print("✅ Excellent ZSC (>80% of self-play)")
    elif zsc_score_soups > 0.6:
        print("✓ Good ZSC (60-80% of self-play)")
    elif zsc_score_soups > 0.4:
        print("⚠️ Moderate ZSC (40-60% of self-play)")
    else:
        print("❌ Poor ZSC (<40% of self-play)")


if __name__ == '__main__':
    main()

# Example usage:
# python evaluate_zsc.py \
#     --ego_checkpoint checkpoints_fcp_standard/fcp_standard_200.keras \
#     --partner_checkpoints fcp_population/policy_0.weights.h5 fcp_population/policy_5.weights.h5 \
#     --partner_names early_policy mid_policy \
#     --num_episodes 50

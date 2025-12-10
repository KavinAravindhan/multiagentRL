"""
FCP Rollout - Standard (No IOP)
Simple episode generation with ego agent + partner from population
"""

import jax
import jax.numpy as jnp
import jax.random as jr
from typing import Dict, List, Any
import numpy as np


def rollout_fcp_episode(
    ego_agent,
    partner_agent,
    env,
    key: jr.PRNGKey,
    num_steps: int = 100,
    ego_is_agent_0: bool = True
) -> Dict[str, Any]:
    """
    Rollout an episode: ego agent + partner from population
    NO hidden state perturbations (standard FCP)
    
    Args:
        ego_agent: Current agent being trained
        partner_agent: Partner from population (can be same for self-play)
        env: Overcooked V2 environment
        key: Random key
        num_steps: Maximum steps
        ego_is_agent_0: Whether ego is agent_0 or agent_1
        
    Returns:
        Trajectory dictionary with ego's data
    """
    key, key_reset = jr.split(key)
    
    # Reset environment
    obs, state = env.reset(key_reset)
    
    # Initialize hidden states (NO perturbations - just zeros)
    ego_hidden = ego_agent.get_initial_hidden_state(1)
    partner_hidden = partner_agent.get_initial_hidden_state(1)
    
    # Determine agent IDs
    ego_id = 'agent_0' if ego_is_agent_0 else 'agent_1'
    partner_id = 'agent_1' if ego_is_agent_0 else 'agent_0'
    ego_idx = 0 if ego_is_agent_0 else 1
    partner_idx = 1 if ego_is_agent_0 else 0
    
    # Trajectory storage (only for ego agent)
    trajectory = {
        'observations': [],
        'actions': [],
        'rewards': [],
        'log_probs': [],
        'values': [],
        'partner_actions': [],  # Track partner behavior
    }
    
    # Episode rollout
    for t in range(num_steps):
        key, key_step, key_ego, key_partner = jr.split(key, 4)
        
        # Store ego observation
        trajectory['observations'].append(obs[ego_id])
        
        actions = {}
        
        # --- Ego Agent Acts ---
        ego_obs = jnp.expand_dims(obs[ego_id], axis=0)
        ego_mask = jnp.expand_dims(state.action_mask[ego_idx], axis=0)
        
        ego_outputs = ego_agent(
            ego_obs,
            hidden=ego_hidden,
            mask=ego_mask,
            training=True,
            key=key_ego
        )
        
        ego_action = int(ego_outputs['actions'][0])
        actions[ego_id] = ego_action
        ego_hidden = ego_outputs['hidden']
        
        # Store ego data
        trajectory['log_probs'].append(float(ego_outputs['log_probs'][0]))
        trajectory['values'].append(float(ego_outputs['value'][0, 0]))
        trajectory['actions'].append(ego_action)
        
        # --- Partner Agent Acts ---
        partner_obs = jnp.expand_dims(obs[partner_id], axis=0)
        partner_mask = jnp.expand_dims(state.action_mask[partner_idx], axis=0)
        
        partner_outputs = partner_agent(
            partner_obs,
            hidden=partner_hidden,
            mask=partner_mask,
            training=False,  # Partner in evaluation mode
            key=key_partner
        )
        
        partner_action = int(partner_outputs['actions'][0])
        actions[partner_id] = partner_action
        partner_hidden = partner_outputs['hidden']
        
        trajectory['partner_actions'].append(partner_action)
        
        # Environment step
        obs, state, rewards, dones, infos = env.step(key_step, state, actions)
        
        # Store reward
        trajectory['rewards'].append(float(rewards[ego_id]))
        
        if dones['__all__']:
            break
    
    # Compute returns
    trajectory['returns'] = compute_discounted_returns(trajectory['rewards'], gamma=0.99)
    trajectory['total_reward'] = sum(trajectory['rewards'])
    trajectory['episode_length'] = len(trajectory['rewards'])
    trajectory['soups_delivered'] = state.soups_delivered
    
    return trajectory


def compute_discounted_returns(rewards: List[float], gamma: float = 0.99) -> List[float]:
    """Compute discounted returns from rewards"""
    returns = []
    G = 0.0
    
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    
    return returns


def analyze_episode_diversity(episodes: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Analyze diversity across episodes (simpler than IOP version)
    
    Args:
        episodes: List of trajectory dictionaries
        
    Returns:
        Dictionary with diversity metrics
    """
    # Reward diversity
    rewards = [ep['total_reward'] for ep in episodes]
    reward_std = float(np.std(rewards))
    reward_range = float(np.max(rewards) - np.min(rewards))
    
    # Action diversity
    all_actions = []
    for episode in episodes:
        all_actions.extend(episode['actions'])
    
    action_counts = np.bincount(all_actions, minlength=6)
    action_probs = action_counts / (np.sum(action_counts) + 1e-8)
    action_entropy = -np.sum(action_probs * np.log(action_probs + 1e-8))
    
    # Partner action diversity
    all_partner_actions = []
    for episode in episodes:
        all_partner_actions.extend(episode['partner_actions'])
    
    partner_action_counts = np.bincount(all_partner_actions, minlength=6)
    partner_action_probs = partner_action_counts / (np.sum(partner_action_counts) + 1e-8)
    partner_action_entropy = -np.sum(partner_action_probs * np.log(partner_action_probs + 1e-8))
    
    return {
        'reward_std': reward_std,
        'reward_range': reward_range,
        'ego_action_entropy': float(action_entropy),
        'partner_action_entropy': float(partner_action_entropy),
    }
"""
Internal Other-Play (IOP) Cohort Rollout System
Generates diverse internal "personalities" for self-play coordination learning
"""

import jax
import jax.numpy as jnp
import jax.random as jr
from typing import Dict, List, Any, Optional
import numpy as np

from ..models.overcooked_v2_agent import create_perturbed_hidden_state


# Expert specialization configurations for IOP diversity
EXPERT_CONFIGS = [
    [0.3, 0.0, 0.0, 0.0],  # Expert 0: Gathering specialist
    [0.0, 0.3, 0.0, 0.0],  # Expert 1: Cooking specialist
    [0.0, 0.0, 0.3, 0.0],  # Expert 2: Recipe specialist
    [0.0, 0.0, 0.0, 0.3],  # Expert 3: Partner coordination specialist
    [0.2, 0.2, 0.0, 0.0],  # Mixed: Gathering + Cooking
    [0.0, 0.2, 0.2, 0.0],  # Mixed: Cooking + Recipe
    [0.0, 0.0, 0.2, 0.2],  # Mixed: Recipe + Partner
    [0.15, 0.15, 0.15, 0.15],  # Balanced: All experts
]

# Gaussian noise levels for each cohort
GAUSSIAN_SIGMAS = [0.05, 0.10, 0.15, 0.20, 0.10, 0.15, 0.20, 0.25]


def rollout_single_cohort(
    agent,
    env,
    key: jr.PRNGKey,
    cohort_id: int,
    num_steps: int = 100,
    use_expert_perturbation: bool = True,
    sigma_scale: float = 1.0
) -> Dict[str, Any]:
    """
    Rollout a single IOP cohort with perturbed hidden states

    Args:
        agent: OvercookedV2Agent model
        env: Overcooked V2 environment
        key: Random key
        cohort_id: Cohort index (0-7 for 8 cohorts)
        num_steps: Maximum steps per episode
        use_expert_perturbation: Whether to use MoE-aligned perturbations
        sigma_scale: Scale factor for Gaussian noise

    Returns:
        Dictionary containing trajectory data
    """
    key, key_reset, key_h0, key_h1 = jr.split(key, 4)

    # Reset environment
    obs, state = env.reset(key_reset)

    # Get base hidden states
    base_hidden = agent.get_initial_hidden_state(1)[0]  # (gru_hidden_dim,)

    # Create perturbed hidden states for both agents
    sigma = GAUSSIAN_SIGMAS[cohort_id] * sigma_scale
    expert_config = EXPERT_CONFIGS[cohort_id] if use_expert_perturbation else None

    hidden_0 = create_perturbed_hidden_state(
        base_hidden, key_h0,
        sigma=sigma,
        expert_config=expert_config,
        strength=0.3
    )

    hidden_1 = create_perturbed_hidden_state(
        base_hidden, key_h1,
        sigma=sigma * 0.9,  # Slightly different for diversity
        expert_config=expert_config,
        strength=0.25
    )

    # Add batch dimension
    hidden_0 = jnp.expand_dims(hidden_0, axis=0)
    hidden_1 = jnp.expand_dims(hidden_1, axis=0)

    hidden_states = {
        'agent_0': hidden_0,
        'agent_1': hidden_1
    }

    # Trajectory storage
    trajectory = {
        'observations': [],
        'actions': [],
        'rewards': [],
        'log_probs': [],
        'values': [],
        'routing_weights': [],
        'hiddens': [],
        'cohort_id': cohort_id,
        'expert_config': expert_config,
        'sigma': sigma
    }

    # Episode rollout
    for t in range(num_steps):
        key, key_step, key_a0, key_a1 = jr.split(key, 4)

        # Store observations
        trajectory['observations'].append({
            'agent_0': obs['agent_0'],
            'agent_1': obs['agent_1']
        })

        actions = {}
        log_probs = []
        values = []
        routing_weights_step = []

        # Both agents act
        for i, agent_id in enumerate(env.agents):
            # Get observation and action mask
            agent_obs = jnp.expand_dims(obs[agent_id], axis=0)  # (1, H, W, C)
            action_mask = jnp.expand_dims(state.action_mask[i], axis=0)  # (1, num_actions)

            # Forward pass (training=True for Gumbel diversity)
            key_agent = key_a0 if i == 0 else key_a1
            outputs = agent(
                agent_obs,
                hidden=hidden_states[agent_id],
                mask=action_mask,
                training=True,  # Enable Gumbel sampling
                key=key_agent
            )

            # Sample action
            action = int(outputs['actions'][0])
            actions[agent_id] = action

            # Update hidden state
            hidden_states[agent_id] = outputs['hidden']

            # Store for GRPO
            log_probs.append(float(outputs['log_probs'][0]))
            values.append(float(outputs['value'][0, 0]))
            routing_weights_step.append(np.array(outputs['routing_weights'][0]))

        # Store trajectory data
        trajectory['actions'].append(actions)
        trajectory['log_probs'].append(log_probs)
        trajectory['values'].append(values)
        trajectory['routing_weights'].append(routing_weights_step)
        trajectory['hiddens'].append({
            'agent_0': np.array(hidden_states['agent_0'][0]),
            'agent_1': np.array(hidden_states['agent_1'][0])
        })

        # Environment step
        obs, state, rewards, dones, infos = env.step(key_step, state, actions)

        # Store reward (cooperative - same for both agents)
        trajectory['rewards'].append(float(rewards['agent_0']))

        # Check termination
        if dones['__all__']:
            break

    # Compute returns
    trajectory['returns'] = compute_discounted_returns(
        trajectory['rewards'],
        gamma=0.99
    )
    trajectory['total_reward'] = sum(trajectory['rewards'])
    trajectory['episode_length'] = len(trajectory['rewards'])

    # V2-specific metrics
    trajectory['soups_delivered'] = state.soups_delivered

    return trajectory


def rollout_iop_cohorts(
    agent,
    env,
    key: jr.PRNGKey,
    num_cohorts: int = 8,
    num_steps: int = 100,
    use_expert_perturbation: bool = True,
    sigma_scale: float = 1.0
) -> List[Dict[str, Any]]:
    """
    Generate K cohorts with diverse perturbations

    This is the core IOP mechanism: one network simulates K different
    "personalities" via hidden state perturbations.

    Args:
        agent: OvercookedV2Agent model
        env: Overcooked V2 environment
        key: Random key
        num_cohorts: Number of cohorts (K)
        num_steps: Steps per episode
        use_expert_perturbation: Use MoE-aligned perturbations
        sigma_scale: Scale Gaussian noise

    Returns:
        List of trajectory dictionaries
    """
    cohorts = []

    for k in range(num_cohorts):
        key, key_cohort = jr.split(key)

        trajectory = rollout_single_cohort(
            agent=agent,
            env=env,
            key=key_cohort,
            cohort_id=k,
            num_steps=num_steps,
            use_expert_perturbation=use_expert_perturbation,
            sigma_scale=sigma_scale
        )

        cohorts.append(trajectory)

    return cohorts


def compute_discounted_returns(rewards: List[float], gamma: float = 0.99) -> List[float]:
    """Compute discounted returns from rewards"""
    returns = []
    G = 0.0

    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)

    return returns


def compute_cohort_advantages(cohorts: List[Dict[str, Any]]) -> np.ndarray:
    """
    Compute normalized advantages for GRPO ranking

    Args:
        cohorts: List of trajectory dictionaries

    Returns:
        advantages: Normalized advantages (num_cohorts,)
    """
    # Extract total rewards
    rewards = np.array([c['total_reward'] for c in cohorts])

    # Normalize (z-score)
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards) + 1e-8

    advantages = (rewards - mean_reward) / std_reward

    return advantages


def analyze_cohort_diversity(cohorts: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Analyze diversity metrics across cohorts

    Args:
        cohorts: List of trajectory dictionaries

    Returns:
        Dictionary with diversity metrics
    """
    # Reward diversity
    rewards = [c['total_reward'] for c in cohorts]
    reward_std = float(np.std(rewards))
    reward_range = float(np.max(rewards) - np.min(rewards))

    # Action diversity (entropy across cohorts)
    all_actions = []
    for cohort in cohorts:
        for action_dict in cohort['actions']:
            all_actions.append(action_dict['agent_0'])
            all_actions.append(action_dict['agent_1'])

    action_counts = np.bincount(all_actions, minlength=6)
    action_probs = action_counts / (np.sum(action_counts) + 1e-8)
    action_entropy = -np.sum(action_probs * np.log(action_probs + 1e-8))

    # Expert routing diversity
    all_routing = []
    for cohort in cohorts:
        for routing_step in cohort['routing_weights']:
            all_routing.append(routing_step[0])  # Agent 0
            all_routing.append(routing_step[1])  # Agent 1

    routing_array = np.array(all_routing)  # (total_steps, num_experts)
    expert_usage = np.mean(routing_array, axis=0)  # Mean usage per expert
    routing_entropy = -np.sum(expert_usage * np.log(expert_usage + 1e-8))

    return {
        'reward_std': reward_std,
        'reward_range': reward_range,
        'action_entropy': float(action_entropy),
        'routing_entropy': float(routing_entropy),
        'expert_usage': expert_usage.tolist()
    }


if __name__ == '__main__':
    # Test IOP rollout
    print("Testing IOP Cohort Rollout...")

    # Import dependencies
    import sys
    sys.path.append('/Users/pchandran/Desktop/Experiments/multiagentRL')

    from src.models.overcooked_v2_agent import OvercookedV2Agent
    from src.utils.mock_overcooked_v2 import make_mock_env

    # Create environment and agent
    env = make_mock_env(max_steps=50)
    agent = OvercookedV2Agent(
        obs_shape=(4, 5, 30),
        num_actions=6,
        encoder_dim=128,
        moe_num_experts=4,
        gru_hidden_dim=256
    )

    # Generate cohorts
    key = jr.PRNGKey(42)
    print("\nGenerating 8 cohorts...")

    cohorts = rollout_iop_cohorts(
        agent=agent,
        env=env,
        key=key,
        num_cohorts=8,
        num_steps=50
    )

    # Analyze results
    print(f"\nCohort Results:")
    for i, cohort in enumerate(cohorts):
        print(f"  Cohort {i}:")
        print(f"    Total reward: {cohort['total_reward']:.2f}")
        print(f"    Episode length: {cohort['episode_length']}")
        print(f"    Soups delivered: {cohort['soups_delivered']}")
        print(f"    Expert config: {cohort['expert_config']}")

    # Compute advantages
    advantages = compute_cohort_advantages(cohorts)
    print(f"\nAdvantages: {advantages}")

    # Diversity analysis
    diversity = analyze_cohort_diversity(cohorts)
    print(f"\nDiversity Metrics:")
    print(f"  Reward std: {diversity['reward_std']:.2f}")
    print(f"  Reward range: {diversity['reward_range']:.2f}")
    print(f"  Action entropy: {diversity['action_entropy']:.3f}")
    print(f"  Routing entropy: {diversity['routing_entropy']:.3f}")
    print(f"  Expert usage: {[f'{x:.3f}' for x in diversity['expert_usage']]}")

    print("\nIOP Cohort Rollout test passed!")

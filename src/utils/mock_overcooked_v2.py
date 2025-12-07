"""
Mock Overcooked V2 Environment for Testing
Simplified version that matches the V2 API for development/testing
"""

import jax
import jax.numpy as jnp
import jax.random as jr
from typing import Dict, Tuple, Any
from dataclasses import dataclass


@dataclass
class OvercookedV2State:
    """State representation for Overcooked V2"""
    agent_positions: jnp.ndarray  # (2, 2) - x, y positions
    agent_orientations: jnp.ndarray  # (2,) - orientations
    ingredient_states: jnp.ndarray  # (3, 3) - tomato, onion, plate states
    pot_state: jnp.ndarray  # (3,) - cooking progress
    recipe_state: jnp.ndarray  # (3,) - current recipe
    timestep: int
    soups_delivered: int
    action_mask: jnp.ndarray  # (2, 6) - valid actions per agent


class MockOvercookedV2:
    """
    Simplified mock of Overcooked V2 environment

    This is a placeholder for testing the IOP framework.
    Replace with actual JaxMARL environment once dependencies are resolved.

    Key features:
    - 30-channel observations (4x5 grid)
    - 6 actions per agent
    - Action masking
    - Cooperative reward
    - Stochastic recipe orders
    """

    def __init__(
        self,
        layout='cramped_room',
        max_steps=400,
        recipe_config=None
    ):
        self.layout = layout
        self.max_steps = max_steps
        self.recipe_config = recipe_config or {
            'num_items': 3,
            'delivery_reward': 20.0
        }

        # Environment specs
        self.grid_height = 4
        self.grid_width = 5
        self.num_channels = 30
        self.num_actions = 6
        self.agents = ['agent_0', 'agent_1']

        # Action space
        self.actions = {
            0: 'North',
            1: 'South',
            2: 'East',
            3: 'West',
            4: 'Interact',
            5: 'Stay'
        }

    def reset(self, key):
        """Reset environment to initial state"""
        key_pos, key_recipe = jr.split(key)

        # Initialize agent positions
        agent_positions = jnp.array([
            [1, 1],  # Agent 0
            [3, 1]   # Agent 1
        ], dtype=jnp.int32)

        agent_orientations = jnp.array([0, 2], dtype=jnp.int32)  # North, South

        # Initialize ingredients (on counters)
        ingredient_states = jnp.zeros((3, 3), dtype=jnp.float32)

        # Initialize pot
        pot_state = jnp.zeros(3, dtype=jnp.float32)

        # Random recipe
        recipe_state = jr.choice(
            key_recipe,
            jnp.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]]),  # Different recipes
            shape=()
        )

        # Action masks (all actions valid initially)
        action_mask = jnp.ones((2, 6), dtype=jnp.float32)

        state = OvercookedV2State(
            agent_positions=agent_positions,
            agent_orientations=agent_orientations,
            ingredient_states=ingredient_states,
            pot_state=pot_state,
            recipe_state=recipe_state,
            timestep=0,
            soups_delivered=0,
            action_mask=action_mask
        )

        obs = self._get_observations(state)

        return obs, state

    def step(self, key, state, actions):
        """Execute one step"""
        # Extract actions
        action_0 = actions['agent_0']
        action_1 = actions['agent_1']

        # Update positions based on movement actions
        new_positions = state.agent_positions.copy()

        # Simple movement logic (no collision detection for mock)
        for i, action in enumerate([action_0, action_1]):
            if action == 0:  # North
                new_positions = new_positions.at[i, 1].add(-1)
            elif action == 1:  # South
                new_positions = new_positions.at[i, 1].add(1)
            elif action == 2:  # East
                new_positions = new_positions.at[i, 0].add(1)
            elif action == 3:  # West
                new_positions = new_positions.at[i, 0].add(-1)

        # Clip to grid bounds
        new_positions = jnp.clip(
            new_positions,
            jnp.array([0, 0]),
            jnp.array([self.grid_width - 1, self.grid_height - 1])
        )

        # Simulate cooking progress
        new_pot_state = state.pot_state + 0.1

        # Check for delivery (simple heuristic)
        key_delivery = jr.split(key)[0]
        delivered = jr.bernoulli(key_delivery, 0.05)  # 5% chance per step
        new_soups = state.soups_delivered + int(delivered)

        # Compute reward
        reward = float(delivered * self.recipe_config['delivery_reward'])

        # Update state
        new_state = OvercookedV2State(
            agent_positions=new_positions,
            agent_orientations=state.agent_orientations,
            ingredient_states=state.ingredient_states,
            pot_state=new_pot_state,
            recipe_state=state.recipe_state,
            timestep=state.timestep + 1,
            soups_delivered=new_soups,
            action_mask=state.action_mask
        )

        # Get observations
        obs = self._get_observations(new_state)

        # Rewards (cooperative - same for both)
        rewards = {
            'agent_0': reward,
            'agent_1': reward
        }

        # Check termination
        done = new_state.timestep >= self.max_steps
        dones = {
            'agent_0': done,
            'agent_1': done,
            '__all__': done
        }

        # Info
        infos = {
            'agent_0': {'soups': new_soups},
            'agent_1': {'soups': new_soups}
        }

        return obs, new_state, rewards, dones, infos

    def _get_observations(self, state):
        """Generate 30-channel observations for both agents"""
        # Create observation with 30 channels
        obs = jnp.zeros((self.grid_height, self.grid_width, self.num_channels))

        # Channel 0-5: Terrain (simplified - just mark some counters)
        obs = obs.at[0, :, 0].set(1.0)  # Top wall
        obs = obs.at[-1, :, 0].set(1.0)  # Bottom wall
        obs = obs.at[:, 0, 0].set(1.0)  # Left wall
        obs = obs.at[:, -1, 0].set(1.0)  # Right wall
        obs = obs.at[1, 2, 1].set(1.0)  # Counter

        # Channel 6-15: Ingredient states (simplified)
        obs = obs.at[1, 1, 6].set(1.0)  # Tomato on counter
        obs = obs.at[1, 3, 11].set(1.0)  # Onion on counter

        # Channel 16-20: Plate states
        obs = obs.at[2, 2, 16].set(1.0)  # Plate on counter

        # Channel 21-24: Agent positions (ego-centric for each agent)
        pos_0 = state.agent_positions[0]
        pos_1 = state.agent_positions[1]
        obs = obs.at[pos_0[1], pos_0[0], 21].set(1.0)  # Agent 0
        obs = obs.at[pos_1[1], pos_1[0], 22].set(1.0)  # Agent 1

        # Channel 25-27: Recipe state
        obs = obs.at[0, 0, 25:28].set(state.recipe_state)

        # Channel 28-29: Stochastic indicators (V2 specific)
        obs = obs.at[0, 0, 28].set(float(state.timestep % 10) / 10.0)  # Delivery timing
        obs = obs.at[0, 0, 29].set(float(state.soups_delivered % 5) / 5.0)  # Recipe order

        # Return dict with both agent observations (same in this mock)
        return {
            'agent_0': obs,
            'agent_1': obs
        }


def make_mock_env(layout='cramped_room', max_steps=400):
    """Factory function to create mock environment"""
    return MockOvercookedV2(layout=layout, max_steps=max_steps)


if __name__ == '__main__':
    # Test mock environment
    print("Testing MockOvercookedV2...")

    env = make_mock_env()
    key = jr.PRNGKey(42)

    # Reset
    obs, state = env.reset(key)
    print(f"\nInitial observation shape: {obs['agent_0'].shape}")
    print(f"Number of agents: {len(env.agents)}")
    print(f"Action space size: {env.num_actions}")

    # Run a few steps
    print(f"\nRunning 5 steps...")
    total_reward = 0

    for step in range(5):
        key, key_step = jr.split(key)

        # Random actions
        actions = {
            'agent_0': int(jr.choice(key_step, 6)),
            'agent_1': int(jr.choice(jr.split(key_step)[1], 6))
        }

        obs, state, rewards, dones, infos = env.step(key_step, state, actions)

        total_reward += rewards['agent_0']

        print(f"  Step {step + 1}: actions={actions}, reward={rewards['agent_0']:.1f}, soups={state.soups_delivered}")

        if dones['__all__']:
            break

    print(f"\nTotal reward: {total_reward:.1f}")
    print(f"Final soups delivered: {state.soups_delivered}")

    print("\nMockOvercookedV2 test passed!")

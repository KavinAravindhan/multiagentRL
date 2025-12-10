"""
Policy Population Manager for Fictitious Co-Play (FCP)
Maintains a pool of past policy checkpoints
"""

import keras
import jax.random as jr
import jax.numpy as jnp
from pathlib import Path
from typing import List, Dict, Any
import numpy as np


class PolicyPopulation:
    """
    Manages a population of past policies for FCP
    Saves only weights (not full models) to avoid serialization issues
    """
    
    def __init__(
        self,
        max_size: int = 10,
        save_dir: str = "fcp_population",
        selection_strategy: str = "prioritized",
        agent_template = None,
        obs_shape: tuple = (4, 5, 30)  # <-- ADD THIS
    ):
        self.max_size = max_size
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.selection_strategy = selection_strategy
        self.agent_template = agent_template
        self.obs_shape = obs_shape  # <-- ADD THIS
        
        # Population metadata
        self.population = []
        self.next_id = 0
        
    def add_policy(
        self,
        agent,
        iteration: int,
        metrics: Dict[str, float]
    ) -> int:
        """
        Add current policy to population (save weights only)
        """
        policy_id = self.next_id
        self.next_id += 1
        
        # Save WEIGHTS only
        save_path = self.save_dir / f"policy_{policy_id}.weights.h5"
        agent.save_weights(save_path)
        
        policy_info = {
            'id': policy_id,
            'iteration': iteration,
            'path': str(save_path),
            'metrics': metrics.copy(),
            'selection_count': 0,
            'win_rate': 0.5,
        }
        
        self.population.append(policy_info)
        
        # Remove oldest if exceeding max size
        if len(self.population) > self.max_size:
            oldest = self.population.pop(0)
            Path(oldest['path']).unlink()
        
        print(f"  📦 Added policy {policy_id} to population (size: {len(self.population)})")
        
        return policy_id
    
    def load_policy(self, policy_info: Dict[str, Any]):
        """
        Load a policy from weights
        Creates a new agent and loads the saved weights
        """
        if self.agent_template is None:
            raise ValueError("Need agent_template to load weights!")
        
        # Clone the agent architecture
        agent_copy = keras.models.clone_model(self.agent_template)
        
        # Build with dummy forward pass
        import jax.numpy as jnp
        dummy_obs = jnp.zeros((1, *self.obs_shape))
        _ = agent_copy(dummy_obs)
        
        # Load saved weights
        agent_copy.load_weights(policy_info['path'])
        
        return agent_copy
    
    def sample_partners(
        self,
        num_partners: int,
        key: jr.PRNGKey
    ) -> List[Dict[str, Any]]:
        """Sample partner policies for training episodes"""
        if len(self.population) == 0:
            return []
        
        num_partners = min(num_partners, len(self.population))
        
        if self.selection_strategy == "uniform":
            indices = jr.choice(
                key,
                len(self.population),
                shape=(num_partners,),
                replace=False
            )
            
        elif self.selection_strategy == "prioritized":
            selection_counts = np.array([p['selection_count'] for p in self.population])
            weights = 1.0 / (selection_counts + 1.0)
            weights = weights / np.sum(weights)
            
            indices = jr.choice(
                key,
                len(self.population),
                shape=(num_partners,),
                replace=False,
                p=weights
            )
            
        elif self.selection_strategy == "recent":
            recent_start = max(0, len(self.population) // 2)
            indices = jr.choice(
                key,
                jnp.arange(recent_start, len(self.population)),
                shape=(num_partners,),
                replace=False
            )
        
        selected = [self.population[int(i)] for i in indices]
        
        for policy_info in selected:
            policy_info['selection_count'] += 1
        
        return selected
    
    def update_win_rate(self, policy_id: int, win_rate: float):
        """Update win rate for prioritized sampling"""
        for policy_info in self.population:
            if policy_info['id'] == policy_id:
                policy_info['win_rate'] = win_rate
                break
    
    def get_stats(self) -> Dict[str, Any]:
        """Get population statistics"""
        if len(self.population) == 0:
            return {'size': 0}
        
        return {
            'size': len(self.population),
            'oldest_iteration': self.population[0]['iteration'],
            'newest_iteration': self.population[-1]['iteration'],
            'avg_selection_count': np.mean([p['selection_count'] for p in self.population]),
            'selection_counts': [p['selection_count'] for p in self.population]
        }
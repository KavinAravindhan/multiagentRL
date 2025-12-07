"""
Logging utilities for experiment tracking
"""

import json
from pathlib import Path
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import numpy as np


class ExperimentLogger:
    """
    Logger for tracking experiment metrics and visualizations
    """

    def __init__(self, log_dir: str, experiment_name: str):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.run_dir = self.log_dir / experiment_name

        # Create directories
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir = self.run_dir / 'plots'
        self.plots_dir.mkdir(exist_ok=True)

        # Metrics storage
        self.metrics_file = self.run_dir / 'metrics.jsonl'
        self.summary_file = self.run_dir / 'summary.json'

    def log_metrics(self, metrics: Dict[str, Any]):
        """Log metrics to JSONL file"""
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')

    def load_metrics(self) -> List[Dict[str, Any]]:
        """Load all metrics from file"""
        if not self.metrics_file.exists():
            return []

        metrics = []
        with open(self.metrics_file, 'r') as f:
            for line in f:
                metrics.append(json.loads(line))
        return metrics

    def save_summary(self, summary: Dict[str, Any]):
        """Save experiment summary"""
        with open(self.summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

    def plot_training_curves(self, metrics_history: List[Dict[str, Any]]):
        """Generate training curve plots"""
        if not metrics_history:
            return

        iterations = [m['iteration'] for m in metrics_history]

        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Training Curves - {self.experiment_name}', fontsize=16)

        # 1. Reward
        ax = axes[0, 0]
        mean_rewards = [m['mean_reward'] for m in metrics_history]
        std_rewards = [m['std_reward'] for m in metrics_history]
        max_rewards = [m['max_reward'] for m in metrics_history]

        ax.plot(iterations, mean_rewards, label='Mean', linewidth=2)
        ax.fill_between(
            iterations,
            np.array(mean_rewards) - np.array(std_rewards),
            np.array(mean_rewards) + np.array(std_rewards),
            alpha=0.3
        )
        ax.plot(iterations, max_rewards, label='Max', linestyle='--', alpha=0.7)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Reward')
        ax.set_title('Episode Reward')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Soups Delivered
        ax = axes[0, 1]
        mean_soups = [m['mean_soups'] for m in metrics_history]
        max_soups = [m['max_soups'] for m in metrics_history]

        ax.plot(iterations, mean_soups, label='Mean', linewidth=2)
        ax.plot(iterations, max_soups, label='Max', linestyle='--', alpha=0.7)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Soups')
        ax.set_title('Soups Delivered (V2 Metric)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Loss Components
        ax = axes[0, 2]
        policy_losses = [m['mean_policy_loss'] for m in metrics_history]
        value_losses = [m['mean_value_loss'] for m in metrics_history]

        ax.plot(iterations, policy_losses, label='Policy Loss', linewidth=2)
        ax.plot(iterations, value_losses, label='Value Loss', linewidth=2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('Loss Components')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. Diversity Metrics
        ax = axes[1, 0]
        reward_stds = [m['reward_std'] for m in metrics_history]
        reward_ranges = [m['reward_range'] for m in metrics_history]

        ax.plot(iterations, reward_stds, label='Reward Std', linewidth=2)
        ax.plot(iterations, reward_ranges, label='Reward Range', linewidth=2, alpha=0.7)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Diversity')
        ax.set_title('Cohort Diversity')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 5. Entropy
        ax = axes[1, 1]
        action_entropy = [m['action_entropy'] for m in metrics_history]
        routing_entropy = [m['routing_entropy'] for m in metrics_history]

        ax.plot(iterations, action_entropy, label='Action Entropy', linewidth=2)
        ax.plot(iterations, routing_entropy, label='Routing Entropy', linewidth=2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Entropy')
        ax.set_title('Action & Routing Entropy')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 6. KL Divergence
        ax = axes[1, 2]
        kl_divs = [m['mean_kl_div'] for m in metrics_history]

        ax.plot(iterations, kl_divs, linewidth=2, color='purple')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('KL Divergence')
        ax.set_title('KL Divergence (Policy Stability)')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save figure
        plot_path = self.plots_dir / 'training_curves.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves: {plot_path}")

        plt.close()

    def plot_expert_usage(self, metrics_history: List[Dict[str, Any]]):
        """Plot expert usage over time"""
        if not metrics_history:
            return

        iterations = [m['iteration'] for m in metrics_history]
        expert_usage = np.array([m['expert_usage'] for m in metrics_history])  # (T, num_experts)

        fig, ax = plt.subplots(figsize=(10, 6))

        expert_names = ['Gathering', 'Cooking', 'Recipe', 'Partner']
        for i in range(4):
            ax.plot(iterations, expert_usage[:, i], label=f'Expert {i} ({expert_names[i]})', linewidth=2)

        ax.set_xlabel('Iteration')
        ax.set_ylabel('Usage Probability')
        ax.set_title('MoE Expert Usage Over Training')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save figure
        plot_path = self.plots_dir / 'expert_usage.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"Saved expert usage plot: {plot_path}")

        plt.close()


if __name__ == '__main__':
    # Test logger
    print("Testing ExperimentLogger...")

    logger = ExperimentLogger(log_dir='logs', experiment_name='test_run')

    # Log some dummy metrics
    for i in range(10):
        metrics = {
            'iteration': i,
            'mean_reward': 10.0 + i * 2.0 + np.random.randn(),
            'std_reward': 5.0 + np.random.randn() * 0.5,
            'max_reward': 15.0 + i * 2.5,
            'mean_soups': 2.0 + i * 0.5,
            'max_soups': int(3 + i * 0.7),
            'mean_policy_loss': 1.0 / (i + 1) + np.random.randn() * 0.1,
            'mean_value_loss': 0.5 / (i + 1) + np.random.randn() * 0.05,
            'mean_kl_div': 0.01 + np.random.randn() * 0.001,
            'mean_entropy': 1.5 + np.random.randn() * 0.1,
            'reward_std': 5.0 + np.random.randn(),
            'reward_range': 10.0 + i * 0.5,
            'action_entropy': 1.6 + np.random.randn() * 0.1,
            'routing_entropy': 1.3 + np.random.randn() * 0.1,
            'expert_usage': [0.25, 0.25, 0.25, 0.25] + np.random.randn(4) * 0.05
        }
        logger.log_metrics(metrics)

    # Load and plot
    metrics_history = logger.load_metrics()
    logger.plot_training_curves(metrics_history)
    logger.plot_expert_usage(metrics_history)

    print("ExperimentLogger test passed!")

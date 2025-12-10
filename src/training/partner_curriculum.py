"""
Partner Difficulty Curriculum for FCP
Progressively trains against stronger partners: self-play → weak → mixed → strong
"""

import numpy as np
from typing import Dict, Any, Optional, List


class PartnerDifficultyCurriculum:
    """
    Curriculum that gradually increases partner difficulty
    
    Philosophy:
    - Start with self-play (easy, consistent partner)
    - Progress to weak/old partners (learn basic coordination)
    - Mix in diverse partners (learn adaptability)
    - Focus on strong/recent partners (optimize performance)
    - End with all partners (robust ZSC)
    
    Stages (5 levels):
    0: 100% self-play                      [Bootstrap phase]
    1: 70% self-play, 30% oldest partners  [Learn from weak partners]
    2: 50% self-play, 50% mixed partners   [Balanced diversity]
    3: 30% self-play, 70% recent partners  [Learn from strong partners]
    4: 0% self-play, 100% all partners     [Full ZSC training]
    """
    
    def __init__(
        self,
        num_stages: int = 5,
        advancement_metric: str = "mean_reward",
        window_size: int = 10,
        min_population_size: int = 3,  # Min population before advancing
        verbose: bool = True
    ):
        """
        Args:
            num_stages: Number of curriculum stages
            advancement_metric: Metric to track ('mean_reward' or 'mean_soups')
            window_size: Number of iterations to average for advancement
            min_population_size: Minimum population before using partners
            verbose: Print advancement messages
        """
        self.num_stages = num_stages
        self.current_stage = 0
        self.advancement_metric = advancement_metric
        self.window_size = window_size
        self.min_population_size = min_population_size
        self.verbose = verbose
        
        # Performance tracking
        self.performance_history = []
        self.stage_entry_iteration = 0
        
        # Stage configurations
        self.stage_configs = self._create_stage_configs()
        
        # Performance thresholds for advancement (tune these!)
        # These should be adjusted based on your environment
        self.thresholds = [
            30,   # Stage 0→1: Basic self-play competence
            50,   # Stage 1→2: Can coordinate with weak partners
            70,   # Stage 2→3: Can handle diverse partners
            90,   # Stage 3→4: Strong with recent partners
            None, # Stage 4: Final stage (no advancement)
        ]
        
        if self.verbose:
            print("\n" + "="*80)
            print("Partner Difficulty Curriculum Initialized")
            print("="*80)
            self._print_stage_details()
    
    def _create_stage_configs(self) -> List[Dict[str, Any]]:
        """
        Define partner selection strategy for each stage
        
        Returns:
            List of stage configurations
        """
        return [
            # Stage 0: Pure self-play (bootstrap)
            {
                'name': 'Bootstrap (Self-Play)',
                'self_play_prob': 1.0,
                'partner_strategy': 'oldest',
                'description': 'Learn basic coordination through self-play'
            },
            # Stage 1: Mostly self-play, introduce weak partners
            {
                'name': 'Weak Partners',
                'self_play_prob': 0.7,
                'partner_strategy': 'oldest',
                'description': 'Learn to coordinate with less skilled partners'
            },
            # Stage 2: Balanced mix
            {
                'name': 'Mixed Partners',
                'self_play_prob': 0.5,
                'partner_strategy': 'uniform',
                'description': 'Develop adaptability across partner skills'
            },
            # Stage 3: Focus on strong partners
            {
                'name': 'Strong Partners',
                'self_play_prob': 0.3,
                'partner_strategy': 'recent',
                'description': 'Optimize coordination with skilled partners'
            },
            # Stage 4: Full diversity (ZSC)
            {
                'name': 'Full Diversity (ZSC)',
                'self_play_prob': 0.0,
                'partner_strategy': 'prioritized',
                'description': 'Robust zero-shot coordination'
            },
        ]
    
    def get_partner_config(self) -> Dict[str, Any]:
        """Get current stage configuration"""
        return self.stage_configs[self.current_stage]
    
    def should_use_self_play(self, episode_idx: int, total_episodes: int) -> bool:
        """
        Determine if a specific episode should use self-play
        
        Args:
            episode_idx: Index of current episode (0 to total_episodes-1)
            total_episodes: Total episodes in this iteration
            
        Returns:
            bool: True if episode should use self-play
        """
        config = self.get_partner_config()
        self_play_count = int(total_episodes * config['self_play_prob'])
        
        # First N episodes are self-play
        return episode_idx < self_play_count
    
    def get_partner_strategy(self) -> str:
        """
        Get partner selection strategy for current stage
        
        Returns:
            str: 'oldest', 'uniform', 'recent', or 'prioritized'
        """
        return self.get_partner_config()['partner_strategy']
    
    def get_num_self_play_episodes(self, total_episodes: int) -> int:
        """Calculate how many self-play episodes to use"""
        config = self.get_partner_config()
        return int(total_episodes * config['self_play_prob'])
    
    def get_num_partner_episodes(self, total_episodes: int) -> int:
        """Calculate how many partner episodes to use"""
        return total_episodes - self.get_num_self_play_episodes(total_episodes)
    
    def can_advance(self, population_size: int) -> bool:
        """
        Check if curriculum can advance (requires sufficient population)
        
        Args:
            population_size: Current size of policy population
            
        Returns:
            bool: True if advancement is possible
        """
        # Can't advance from final stage
        if self.current_stage >= self.num_stages - 1:
            return False
        
        # Need minimum population to use partners
        if population_size < self.min_population_size:
            return False
        
        return True
    
    def update(
        self,
        metrics: Dict[str, Any],
        iteration: int,
        population_size: int
    ) -> bool:
        """
        Update curriculum based on performance
        
        Args:
            metrics: Performance metrics from training
            iteration: Current training iteration
            population_size: Current size of policy population
            
        Returns:
            bool: True if stage advanced
        """
        # Track performance
        performance = metrics.get(self.advancement_metric, 0.0)
        self.performance_history.append(performance)
        
        # Keep only recent window
        if len(self.performance_history) > self.window_size:
            self.performance_history.pop(0)
        
        # Check if we can and should advance
        if not self.can_advance(population_size):
            return False
        
        # Need enough data points
        if len(self.performance_history) < self.window_size:
            return False
        
        # Check performance threshold
        avg_performance = np.mean(self.performance_history)
        threshold = self.thresholds[self.current_stage]
        
        if threshold is None:  # Final stage
            return False
        
        # Advance if threshold met
        if avg_performance >= threshold:
            old_stage = self.current_stage
            self.current_stage += 1
            self.performance_history = []  # Reset for next stage
            self.stage_entry_iteration = iteration
            
            if self.verbose:
                self._print_advancement(old_stage, avg_performance, threshold, iteration)
            
            return True
        
        return False
    
    def _print_advancement(
        self,
        old_stage: int,
        performance: float,
        threshold: float,
        iteration: int
    ):
        """Print curriculum advancement message"""
        old_config = self.stage_configs[old_stage]
        new_config = self.stage_configs[self.current_stage]
        
        print("\n" + "="*80)
        print("🎓 CURRICULUM ADVANCED!")
        print("="*80)
        print(f"Iteration: {iteration}")
        print(f"Performance: {performance:.2f} (threshold: {threshold})")
        print(f"\nStage {old_stage} → Stage {self.current_stage}")
        print(f"  From: {old_config['name']}")
        print(f"  To:   {new_config['name']}")
        print(f"\nNew Configuration:")
        print(f"  Self-play probability: {new_config['self_play_prob']:.1%}")
        print(f"  Partner strategy: {new_config['partner_strategy']}")
        print(f"  Description: {new_config['description']}")
        print("="*80 + "\n")
    
    def _print_stage_details(self):
        """Print all stage details at initialization"""
        for i, config in enumerate(self.stage_configs):
            print(f"\nStage {i}: {config['name']}")
            print(f"  Self-play: {config['self_play_prob']:.1%}")
            print(f"  Partner strategy: {config['partner_strategy']}")
            print(f"  Threshold: {self.thresholds[i]}")
            print(f"  Description: {config['description']}")
        print()
    
    def get_stage_info(self) -> Dict[str, Any]:
        """
        Get detailed information about current stage
        
        Returns:
            dict: Stage information for logging
        """
        config = self.get_partner_config()
        
        info = {
            'current_stage': self.current_stage,
            'stage_name': config['name'],
            'total_stages': self.num_stages,
            'self_play_prob': config['self_play_prob'],
            'partner_strategy': config['partner_strategy'],
            'avg_recent_performance': float(np.mean(self.performance_history)) if self.performance_history else 0.0,
            'performance_history_length': len(self.performance_history),
            'stage_entry_iteration': self.stage_entry_iteration,
        }
        
        # Add threshold info
        if self.current_stage < len(self.thresholds) and self.thresholds[self.current_stage] is not None:
            info['next_threshold'] = self.thresholds[self.current_stage]
            info['threshold_progress'] = (
                info['avg_recent_performance'] / info['next_threshold']
                if info['next_threshold'] > 0 else 0.0
            )
        else:
            info['next_threshold'] = None
            info['threshold_progress'] = 1.0
        
        return info
    
    def get_progress_summary(self) -> str:
        """Get human-readable progress summary"""
        info = self.get_stage_info()
        
        summary = f"Stage {info['current_stage']}/{info['total_stages']-1}: {info['stage_name']}\n"
        summary += f"  Self-play: {info['self_play_prob']:.0%} | Strategy: {info['partner_strategy']}\n"
        
        if info['next_threshold'] is not None:
            summary += f"  Progress: {info['avg_recent_performance']:.1f}/{info['next_threshold']} "
            summary += f"({info['threshold_progress']:.0%})"
        else:
            summary += f"  Final stage"
        
        return summary
    
    def reset(self):
        """Reset curriculum to initial stage"""
        self.current_stage = 0
        self.performance_history = []
        self.stage_entry_iteration = 0
        
        if self.verbose:
            print("Curriculum reset to Stage 0")
    
    def set_stage(self, stage: int):
        """Manually set curriculum stage (for testing)"""
        if 0 <= stage < self.num_stages:
            self.current_stage = stage
            self.performance_history = []
            
            if self.verbose:
                print(f"Curriculum manually set to Stage {stage}")
        else:
            raise ValueError(f"Invalid stage {stage}. Must be 0-{self.num_stages-1}")
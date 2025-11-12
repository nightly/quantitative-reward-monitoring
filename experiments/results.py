from dataclasses import dataclass, field
from typing import List, Union, Tuple, Any
import numpy as np

@dataclass
class Results:
    # episode_counts: List[int] = field(default_factory=list)

    rewards_base: List[float] = field(default_factory=list)
    rewards_bool: List[float] = field(default_factory=list)
    rewards_quant: List[float] = field(default_factory=list)
    
    converged_eps_base: List[float] = field(default_factory=list)
    converged_eps_bool: List[float] = field(default_factory=list)
    converged_eps_quant: List[float] = field(default_factory=list)

    converged_times_base: List[float] = field(default_factory=list)
    converged_times_bool: List[float] = field(default_factory=list)
    converged_times_quant: List[float] = field(default_factory=list)

    task_completion_base: List[float] = field(default_factory=list)
    task_completion_bool: List[float] = field(default_factory=list)
    task_completion_quant: List[float] = field(default_factory=list)

    construction_times_bool: List[float] = field(default_factory=list)
    construction_times_quant: List[float] = field(default_factory=list)

    best_agent: Any = None
    best_reward: float = 0.0

    def compute_statistics(self):
        """
        Convert all list attributes to NumPy arrays on-the-fly and compute
        relevant statistics.
        Returns a dict with the computed values.
        """
        # episode_counts  = np.array(self.episode_counts)

        rewards_base  = np.array(self.rewards_base)
        rewards_bool  = np.array(self.rewards_bool)
        rewards_quant = np.array(self.rewards_quant)

        converged_eps_base  = np.array(self.converged_eps_base)
        converged_eps_bool  = np.array(self.converged_eps_bool)
        converged_eps_quant = np.array(self.converged_eps_quant)

        converged_times_base  = np.array(self.converged_times_base)
        converged_times_bool  = np.array(self.converged_times_bool)
        converged_times_quant = np.array(self.converged_times_quant)

        bool_construct_time = np.array(self.construction_times_bool)
        quant_construct_time = np.array(self.construction_times_quant)
        
        task_completion_base = np.array(self.task_completion_base)
        task_completion_bool = np.array(self.task_completion_bool)
        task_completion_quant = np.array(self.task_completion_quant)

        statistics = {
            # "episode_counts": episode_counts,
            "rewards_base": rewards_base,
            "rewards_bool": rewards_bool,
            "rewards_quant": rewards_quant,
            "task_completion_base": task_completion_base,
            "task_completion_bool": task_completion_bool,
            "task_completion_quant": task_completion_quant,
            "cvgd_eps_base": converged_eps_base,
            "cvgd_eps_bool": converged_eps_bool,
            "cvgd_eps_quant": converged_eps_quant,
            "cvgd_times_base": converged_times_base,
            "cvgd_times_bool": converged_times_bool,
            "cvgd_times_quant": converged_times_quant,

            "mean_bool_construction_time": np.mean(bool_construct_time),
            "mean_quant_construction_time": np.mean(quant_construct_time),

            "mean_rewards_base":  np.mean(rewards_base, axis=0),
            "mean_rewards_bool":  np.mean(rewards_bool, axis=0), 
            "mean_rewards_quant": np.mean(rewards_quant, axis=0),
            "mean_task_completion_base": np.mean(task_completion_base, axis=0),
            "mean_task_completion_bool": np.mean(task_completion_bool, axis=0),
            "mean_task_completion_quant": np.mean(task_completion_quant, axis=0),

            "std_rewards_base":   np.std(rewards_base, axis=0),
            "std_rewards_bool":   np.std(rewards_bool, axis=0),
            "std_rewards_quant":  np.std(rewards_quant, axis=0),
            "std_task_completion_base":   np.std(task_completion_base, axis=0),
            "std_task_completion_bool":   np.std(task_completion_bool, axis=0),
            "std_task_completion_quant":  np.std(task_completion_quant, axis=0),

            "mean_converged_ep_base":  np.mean(converged_eps_base),
            "std_converged_ep_base":  np.std(converged_eps_base),
            "mean_converged_ep_bool":  np.mean(converged_eps_bool),
            "std_converged_ep_bool":  np.std(converged_eps_bool),
            "mean_converged_ep_quant": np.mean(converged_eps_quant),
            "std_converged_ep_quant": np.std(converged_eps_quant),

            "mean_converged_time_base":  np.mean(converged_times_base),
            "std_converged_time_base":  np.std(converged_times_base),
            "mean_converged_time_bool":  np.mean(converged_times_bool),
            "std_converged_time_bool":  np.std(converged_times_bool),
            "mean_converged_time_quant": np.mean(converged_times_quant),
            "std_converged_time_quant": np.std(converged_times_quant),
        }

        return statistics
    
def save_results(stats: dict[str, Any], dir: str):
    np.savez(f"{dir}/reward_log.npz", **stats)
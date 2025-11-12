from src.reward_monitors.bool import BoolMonitor
from src.reward_monitors.common import *
from src.reward_monitors.augmentation import *
from src.reward_monitors.config import RMConfig
from src.reward_monitors.bool.syntax import *

import gymnasium as gym
from flloat.parser.ltlf import LTLfParser
from typing import List, Sequence
import graphviz
import numpy as np

class BoolRewardWrapper(gym.Wrapper):
    def __init__(self, env, spec_rewards: List[RewardSpecPair], max_steps_per_episode: int,
                  config = RMConfig()):
        super().__init__(env)
        self.max_steps_per_episode = max_steps_per_episode
        self.current_step = 0
        self.cache = {} # Cache return results
        self.config = config

       # Build monitors
        self.rms: List[BoolMonitor] = [
            BoolMonitor(spec.formula_str, spec.reward_scalar) for spec in spec_rewards
        ]

        if self.config.use_safety:
            # Identify which monitors are safety ones (no F / no U)
            self._is_safety = np.array(
                [is_safety_formula_flloat(spec.formula_str) for spec in spec_rewards],
                dtype=bool
            )
            # Keep formulas around for info/debugging
            self._formulas = [spec.formula_str for spec in spec_rewards]

        if self.config.non_markovian:
            # Augmented state space helpers
            self._k = len(self.rms)
            self._radices = _monitor_radices(self.rms)  # array of |S_i|

            # Build augmented observation space
            self.observation_space = build_augmented_space(self.env.observation_space, self._radices)

    def extract_fluents(self, obs, action):
        raise NotImplementedError
    
    def extract_completion(self, obs, action) -> float:
         raise NotImplementedError
    
    # ----- monitor state helper -----
    def _monitor_digits_zero_based(self) -> tuple[int, ...]:
        """
        Tuple of zero-based monitor state indices (each in 0..|S_i|-1).
        """
        return tuple(rm.current_state_index() for rm in self.rms)

    # ----------------------------------------------------

    def step(self, action):
        self.current_step += 1
        obs, _, terminated, truncated, info = self.env.step(action)

        # 1) Advance all monitors using current fluents
        fluents = self.extract_fluents(obs, action)
        for rm in self.rms:
            rm.step(fluents)

        # 2) Safety gate: any safety monitor non-accepting?
        safety_viols_idx = []
        if self.config.use_safety:
            for i, rm in enumerate(self.rms):
                if self._is_safety[i] and self._is_non_accepting(rm):
                    safety_viols_idx.append(i)

        # 3) Reward: either safety_zeta or normal sum
        if self.config.use_safety and safety_viols_idx:
            reward = float(self.config.safety_zeta)
            info["safety_violation"] = True
            info["safety_violation_indices"] = tuple(safety_viols_idx)
            info["safety_violation_formulas"] = tuple(self._formulas[i] for i in safety_viols_idx)
        else:
            reward = 0.0
            for rm in self.rms:
                reward += rm.reward()
            info["safety_violation"] = False

        done = terminated or truncated or (self.current_step >= self.max_steps_per_episode)
        info["task_completion"] = -1
        if done:
            info["task_completion"] = self.extract_completion(obs, action)

        if self.config.non_markovian:
            info["monitor_state_ids"] = self._monitor_digits_zero_based()
            obs = augment_obs(
                self.env.observation_space, obs,
                self._monitor_digits_zero_based(), self._radices
            )

        return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        for rm in self.rms:
            rm.reset()
        self.current_step = 0
        obs, info = self.env.reset(**kwargs)

        if self.config.non_markovian:
            info["monitor_state_ids"] = self._monitor_digits_zero_based()
            obs = augment_obs(self.env.observation_space, obs,
                        self._monitor_digits_zero_based(), self._radices)

        if self.config.use_safety:
            info["safety_violation"] = False
            info["safety_violation_indices"] = ()
            info["safety_violation_formulas"] = ()

        return obs, info

    @staticmethod
    def _is_non_accepting(rm: BoolMonitor) -> bool:
        """Used for violation condition for safety specs: monitor is in a non-accepting state."""
        return rm.current_state not in rm.automaton.accepting_states
    
    def export(self, to_file = True, dir="exports", filename="bool_rm.viz") -> list[graphviz.Digraph]:
        exported_graphs = []
        base, ext = filename.rsplit(".", 1)
        for idx, rm in enumerate(self.rms, start=1):
            base, ext = filename.rsplit(".", 1)
            monitor_filename = f"{base}_{idx}.{ext}"
            graph = rm.export(to_file=to_file, dir=dir, filename=monitor_filename)
            exported_graphs.append(graph)
        return exported_graphs
    

def _monitor_radices(rms: Sequence[BoolMonitor]) -> np.ndarray:
    """
    Radix sizes per monitor = |S_i| (number of states, zero-based).
    """
    if not rms:
        return np.array([], dtype=np.int64)
    return np.array([rm.num_states() for rm in rms], dtype=np.int64)
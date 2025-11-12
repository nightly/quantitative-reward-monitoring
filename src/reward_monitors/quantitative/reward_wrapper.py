import gymnasium as gym
from src.reward_monitors.quantitative import *
from src.reward_monitors.config import RMConfig
from pylogics.parsers.ltl import parse_ltl
import graphviz
import numpy as np
from typing import List, Any, Sequence

from src.reward_monitors.common import RewardSpecPair
from src.reward_monitors.augmentation import build_augmented_space, augment_obs
from src.reward_monitors.quantitative.syntax import is_safety_formula_pylogics

EPS = 1e-12  # numerical tolerance for "zero"

class QuantitativeRewardWrapper(gym.Wrapper):
    def __init__(self, env, spec_rewards: List[RewardSpecPair], max_steps_per_episode: int,
                 config: RMConfig = RMConfig()):
        super().__init__(env)
        self.max_steps_per_episode = int(max_steps_per_episode)
        self.current_step = 0
        self.config = config

        # Build original monitors.
        self._sub_monitors: List[RewardMonitor] = [
            create_monitor(parse_ltl(pair.formula_str), "")
            for pair in spec_rewards
        ]
        # The register key for each subformula's value (last register in each sub-monitor).
        self._value_keys: List[str] = [list(m.V.keys())[-1] for m in self._sub_monitors]
        self._formulas: List[str] = [p.formula_str for p in spec_rewards]

        # Mark which specs are safety (no F / no U, etc., per your pylogics check)
        if self.config.use_safety:
            self._is_safety = np.array(
                [is_safety_formula_pylogics(parse_ltl(p.formula_str)) for p in spec_rewards],
                dtype=bool
            )

        if self.config.non_markovian:
            self._k = len(self._sub_monitors)
            self._radices = np.array([m.num_states() for m in self._sub_monitors], dtype=np.int64)  # |S_i|

        # Pair with scalars and build the *combined* product monitor for stepping/reward
        self._spec_pairs = list(zip(self._sub_monitors, [p.reward_scalar for p in spec_rewards]))
        self.rm: RewardMonitor = combine_monitors(self._spec_pairs)

        if self.config.non_markovian:
            # Build augmented observation space
            self.observation_space = build_augmented_space(self.env.observation_space, self._radices)
        
    # --- user hooks ---
    def extract_fluents(self, obs, action):
        raise NotImplementedError

    def extract_completion(self, obs, action) -> float:
        raise NotImplementedError
    # ------------------

    # --- helpers for monitor indices/augmentation ---
    def _monitor_code_zero_based(self) -> int:
        """Product-state index for the combined monitor (0..Π|S_i|-1)."""
        if self._k == 0:
            return 0
        return self.rm.current_state_index_zero_based()  # == rm.current_state - 1

    def _monitor_digits_zero_based(self) -> List[int]:
        """Per-monitor digits decoded from the product-state index."""
        if self._k == 0:
            return []
        return _decode_mixed_radix_zero_based(self._monitor_code_zero_based(), self._radices)
    # -----------------------------------------------

    # --- Gym API ---
    def step(self, action):
        self.current_step += 1
        obs, _, terminated, truncated, info = self.env.step(action)
        info = dict(info) if info is not None else {}

        # advance combined monitor and compute reward
        fluents = self.extract_fluents(obs, action)
        self.rm.step(fluents)

        # ---- SAFETY GATE (quantitative) ----
        safety_viols_idx = []
        if self.config.use_safety:
            for i, is_safe in enumerate(self._is_safety):
                if not is_safe:
                    continue
                # For each safety spec, read its value from the combined monitor registers.
                v_key = self._value_keys[i]
                v_val = float(self.rm.V[v_key])
                # “Violation” = spec is FALSE now (<= 0 within tolerance).
                if v_val <= EPS:
                    safety_viols_idx.append(i)

        if self.config.use_safety and safety_viols_idx:
            reward = float(self.config.safety_zeta)
            info["safety_violation"] = True
            info["safety_violation_indices"] = tuple(safety_viols_idx)
            info["safety_violation_formulas"] = tuple(self._formulas[i] for i in safety_viols_idx)
        else:
            reward = float(self.rm.reward())
            info["safety_violation"] = False
        # ------------------------------------

        done = terminated or truncated or (self.current_step >= self.max_steps_per_episode)
        info["task_completion"] = -1
        if done:
            info["task_completion"] = self.extract_completion(obs, action)

        if self.config.non_markovian:
            digits = self._monitor_digits_zero_based()  # per-spec zero-based digits
            info["monitor_state_ids"] = digits
            obs = augment_obs(self.env.observation_space, obs, digits, self._radices)

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        # rebuild combined monitor to reset registers and state
        for m in self._sub_monitors:
            m.reset()
        self.current_step = 0
        self.rm = combine_monitors(self._spec_pairs)

        obs, info = self.env.reset(**kwargs)
        info = dict(info) if info is not None else {}

        if self.config.non_markovian:
            digits = self._monitor_digits_zero_based()
            info["monitor_state_ids"] = digits
            obs = augment_obs(self.env.observation_space, obs, digits, self._radices)

        if self.config.use_safety:
            info["safety_violation"] = False
            info["safety_violation_indices"] = ()
            info["safety_violation_formulas"] = ()

        return obs, info
    
    def export(self, to_file=True, dir="exports", filename="quant_rm.viz") -> graphviz.Digraph:
        return export_rfsm(self, to_file, dir, filename)

def _decode_mixed_radix_zero_based(code: int, radices: Sequence[int]) -> List[int]:
    """
    Given a non-negative integer `code` and radices [r0, r1, ...],
    return zero-based digits [d0, d1, ...] such that:
      code = d0 + r0 * (d1 + r1 * (d2 + ...)), with 0 <= dk < rk.
    """
    out: List[int] = []
    c = int(code)
    for r in radices:
        r0 = int(r)
        out.append(c % r0)
        c //= r0
    return out

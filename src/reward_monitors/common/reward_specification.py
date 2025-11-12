from dataclasses import dataclass
from typing import List

@dataclass
class RewardSpecPair:
    formula_str: str
    reward_scalar: float
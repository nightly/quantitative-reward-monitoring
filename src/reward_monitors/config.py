from dataclasses import dataclass

@dataclass
class RMConfig:
    """ A config for a reward monitor. Applies to both Boolean and quantitative reward monitors."""

    # A safety monitor, when any safety property (syntactically identified) is violated, blocks all other rewards.
    # Some domains will terminate when a safety property is violated, so this isn't needed.
    use_safety: bool = False
    
    # If any safety property is violated, assign a reward of zeta. This can be zero or a negative scalar, it can depend
    # on the domain. You would want this to be equal/larger in negative magnitude than anything else in the environment.
    safety_zeta: float = -999
    
    # Learn on product MDP x RM states (only needed for temporally-extended specs).
    non_markovian: bool = False
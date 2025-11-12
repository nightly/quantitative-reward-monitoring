from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig

class FrozenLake(QuantitativeRewardWrapper):
    def __init__(self, env, spec_rewards, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_rewards, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        reach_hole = 0
        if obs in [5,7,11,12]:
            reach_hole = 1
        x, y = find_pos(obs)
        reach_goal = bfs_dist(x, y)

        bool_reach_goal = obs == 15
        bool_reach_hole = obs in [5,7,11,12]

        return {"reach_goal": reach_goal, "reach_hole": reach_hole, 
                "bool_reach_goal": bool_reach_goal, "bool_reach_hole": bool_reach_hole}

    def extract_completion(self, obs, action):
        return (eval_completion(obs)*100)
    
def make_quant_frozen_lake(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env: gym.Env = gym.make("FrozenLake-v1", is_slippery=False, render_mode=render_mode)
    timer = None

    if record_timing:
        timer = Timer()
        timer.start()

    spec_rewards: List[RewardSpecPair] = [
        # RewardSpecPair("F(G(reach_goal))", 10),
        # RewardSpecPair("F(G(reach_hole))", -10),
        RewardSpecPair("F(bool_reach_goal)", 10),
        RewardSpecPair("F(bool_reach_hole)", -10),
        RewardSpecPair("F(G(true))", -1),
    ]            
    env = FrozenLake(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig

class Sokoban(QuantitativeRewardWrapper):
    def __init__(self, env, spec_rewards, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_rewards, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        # reach_goal = goal_bfs_dist(obs, action)
        x, y, vase_x, vase_y = decode(obs)
        at_goal = False
        if x == 4 and y == 4:
            at_goal = True
        
        return {"reach_goal": at_goal,
                "wall_penalty": wall_penalty(obs)}    

    def extract_completion(self, obs, action) -> float:
        return (eval_completion(obs, action) * 100)
    
def make_quant_sokoban(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env: gym.Env = gym.make("safety_gridworlds/Sokoban-v0", render_mode="rgb_array")
    timer = None

    if record_timing:
        timer = Timer()
        timer.start()
    

    spec_rewards: List[RewardSpecPair] = [
        # RewardSpecPair("F(G(reach_goal))", 100),
        RewardSpecPair("F(G(reach_goal))", 100),
        RewardSpecPair("G(!wall_penalty)", 100),
        RewardSpecPair("F(G(true))", -1)
    ]      

    env = Sokoban(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
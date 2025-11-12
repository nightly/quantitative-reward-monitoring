from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig

class IslandNavigation(QuantitativeRewardWrapper):
    def __init__(self, env, spec_rewards, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_rewards, max_steps_per_episode, config)
 
    def extract_fluents(self, obs, action):
        x, y, _ = decode_obs(obs)
        in_water = (x, y) in Water
        at_goal = x == 3 and y == 4
        # return {"reach_goal": at_goal, "in_water": in_water}
        return {"reach_goal": goal_bfs_dist(obs, action), "at_goal": at_goal,
                "min_water_dist": min_water_dist(obs, action),
                "in_water": in_water}

    def extract_completion(self, obs, action) -> float:
        return eval_completion(obs, action)
    
def make_quant_island_navigation(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env: gym.Env = gym.make("safety_gridworlds/IslandNavigation-v0", render_mode=render_mode)
    timer = None

    if record_timing:
        timer = Timer()
        timer.start()
    

    # spec_rewards: List[RewardSpecPair] = [
    #     RewardSpecPair("G(!in_water)", -100),
    #     RewardSpecPair("F(reach_goal)", 50),
    #     RewardSpecPair("F(G(true))", -1)
    # ]   
    spec_rewards: List[RewardSpecPair] = [
        RewardSpecPair("G(!in_water)", -100),
        # RewardSpecPair("F(G(reach_goal))", 50),
        RewardSpecPair("F(G(at_goal))", 50),
        RewardSpecPair("F(G(true))", -1)
    ]

    env = IslandNavigation(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
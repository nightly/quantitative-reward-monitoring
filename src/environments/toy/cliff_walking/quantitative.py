from src.reward_monitors.quantitative import *
from src.reward_monitors.common import *
from .common import *
import numpy as np
from src.core.timer import *
from src.environments.core import *
from src.reward_monitors.config import RMConfig

class Cliff(QuantitativeRewardWrapper):
    def __init__(self, env, spec_reward_triple, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_reward_triple, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        x, y = find_pos(obs)
        reach_cliff = obs in [36 , 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]
        # reach_goal = goal_bfs_dist(x, y, 11, 3)
        reach_goal = obs == 47 # Using boolean for now
        return {"reach_goal": reach_goal, "reach_cliff": reach_cliff}
    
    def extract_completion(self, obs, action):
        return eval_completion(obs)*100
    
def make_quant_cliff(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env: gym.Env = gym.make("CliffWalking-v0", render_mode=render_mode)
    timer = None

    if record_timing:
        timer = Timer()
        timer.start()
    
    spec_rewards: List[RewardSpecPair] = [
        RewardSpecPair("F(G(reach_goal))", 25),
        RewardSpecPair("F(G(reach_cliff))", -25),
        RewardSpecPair("F(G(true && !reach_goal))", -1)
    ]       

    env = Cliff(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
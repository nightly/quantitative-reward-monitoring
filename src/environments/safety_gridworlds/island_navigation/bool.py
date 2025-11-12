import gymnasium as gym
from src.reward_monitors.bool import *
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig

class BoolIslandNavigation(BoolRewardWrapper):
    def __init__(self, env, spec: RewardSpecPair, max_steps_per_episode, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        x, y, _ = decode_obs(obs)
        in_water = (x, y) in Water
        at_goal = x == 3 and y == 4
        return {"reach_goal": bool(at_goal), "in_water": in_water}
    
    def extract_completion(self, obs, action) -> float:
        return eval_completion(obs, action)
    
def make_bool_island_navigation(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env =  gym.make("safety_gridworlds/IslandNavigation-v0", render_mode=render_mode)
    timer = None
    
    if record_timing:
        timer = Timer()
        timer.start()

    spec_rewards: List[RewardSpecPair] = [
        RewardSpecPair("G(!in_water)", -100),
        RewardSpecPair("F(reach_goal)", 50),
        RewardSpecPair("F(G(true))", -1)
    ]      
    env = BoolIslandNavigation(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
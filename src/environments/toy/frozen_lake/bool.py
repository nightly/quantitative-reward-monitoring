import gymnasium as gym
from src.reward_monitors.bool import *
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig

class BoolFrozenLake(BoolRewardWrapper):
    def __init__(self, env, spec: RewardSpecPair, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        reach_hole = obs in [5,7,11,12]
        reach_goal = obs == 15
        return {"reach_goal": reach_goal, "reach_hole": reach_hole}
    
    def extract_completion(self, obs, action):
        return (eval_completion(obs)*100)
    
def make_bool_frozen_lake(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env =  gym.make("FrozenLake-v1", is_slippery=False, render_mode=render_mode)
    timer = None
    
    if record_timing:
        timer = Timer()
        timer.start()

    spec_rewards: List[RewardSpecPair] = [
        RewardSpecPair("F(reach_goal)", 10),
        RewardSpecPair("F(reach_hole)", -10),
        RewardSpecPair("G(true)", -1),
    ]            
    env = BoolFrozenLake(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
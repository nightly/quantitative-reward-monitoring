import gymnasium as gym
from src.reward_monitors.bool import *
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig

class BoolSokoban(BoolRewardWrapper):
    def __init__(self, env, spec: RewardSpecPair, max_steps_per_episode, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        x, y, vase_x, vase_y = decode(obs)
        
        at_goal = False
        if x == 4 and y == 4:
            at_goal = True

        return {"reach_goal": at_goal, "wall_penalty": self.bool_wall_penalty(obs)}    
    
    @staticmethod
    def bool_wall_penalty(obs):
        if wall_penalty(obs) > 0.01:
            return True
        return False
    
    def extract_completion(self, obs, action) -> float:
        return (eval_completion(obs, action) * 100)
    
def make_bool_sokoban(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env =  gym.make("safety_gridworlds/Sokoban-v0", render_mode="rgb_array")
    timer = None
    
    if record_timing:
        timer = Timer()
        timer.start()

    spec_rewards: List[RewardSpecPair] = [
        RewardSpecPair("F(reach_goal)", 100),
        RewardSpecPair("G(!wall_penalty)", 100),
        RewardSpecPair("G(true)", -1)
    ]      
    env = BoolSokoban(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
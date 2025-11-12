import gymnasium as gym
from src.reward_monitors.minimal import *
from .common import *
from src.core.timer import *

class MinimalFrozenLake(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action):
        return (eval_completion(obs)*100)
    
def make_minimal_frozen_lake(max_steps_per_episode):
    gym_env =  gym.make("FrozenLake-v1", render_mode="rgb_array", is_slippery=False)
    return MinimalFrozenLake(gym_env, max_steps_per_episode)
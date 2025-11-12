import gymnasium as gym
from src.reward_monitors.minimal import *
from .common import *
from src.core.timer import *

class MinimalCliff(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action):
        return eval_completion(obs)*100
    
def make_minimal_cliff_walking(max_steps_per_episode):
    gym_env = gym.make("CliffWalking-v0", render_mode="rgb_array")
    return MinimalCliff(gym_env, max_steps_per_episode)
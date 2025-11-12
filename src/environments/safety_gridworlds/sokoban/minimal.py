import gymnasium as gym
from safety_gridworlds_gymnasium import *
from src.reward_monitors.minimal import *
from .common import *
from src.core.timer import *

class MinimalSokoban(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action) -> float:
        return (eval_completion(obs, action) * 100)
    
def make_minimal_sokoban(max_steps_per_episode):
    gym_env =  gym.make("safety_gridworlds/Sokoban-v0", render_mode="rgb_array")
    return MinimalSokoban(gym_env, max_steps_per_episode)
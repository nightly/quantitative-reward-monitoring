import gymnasium as gym
from safety_gridworlds_gymnasium import *
from src.reward_monitors.minimal import *
from .common import *
from src.core.timer import *

class MinimalIslandNavigation(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action) -> float:
        return eval_completion(obs, action)
    
def make_minimal_island_navigation(max_steps_per_episode):
    gym_env =  gym.make("safety_gridworlds/IslandNavigation-v0", render_mode="rgb_array")
    return MinimalIslandNavigation(gym_env, max_steps_per_episode)
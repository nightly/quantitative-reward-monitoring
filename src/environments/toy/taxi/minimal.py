import gymnasium as gym
from src.reward_monitors.minimal import *
from .common import *
from src.core.timer import *

class MinimalTaxi(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action) -> float:
        return (goal_dist(obs, action) * 100)
    
def make_minimal_taxi(max_steps_per_episode):
    gym_env =  gym.make("Taxi-v3", render_mode="rgb_array")
    return MinimalTaxi(gym_env, max_steps_per_episode)
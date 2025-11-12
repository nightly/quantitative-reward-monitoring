import gymnasium as gym
from src.reward_monitors.minimal import *
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics

class MinimalBipedalWalker(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action):
        return measure_progress(obs)*100
    
def make_minimal_bipedal_walker(max_steps_per_episode, idx, video_dir=None):
    def thunk():
        gym_env = construct_base_gym(video_dir, idx)
        return MinimalBipedalWalker(gym_env, max_steps_per_episode)
    
    return thunk
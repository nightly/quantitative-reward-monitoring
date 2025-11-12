import gymnasium as gym
from src.reward_monitors.minimal import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from .common import *

class MinimalPendulum(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action):
        return measure_progress(obs)*100
    
def make_minimal_pendulum(max_steps_per_episode, idx, video_dir=None):
    def thunk():
        gym_env = construct_base_gym(video_dir, idx)
        return MinimalPendulum(gym_env, max_steps_per_episode)
    
    return thunk
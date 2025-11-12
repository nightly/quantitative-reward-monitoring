import gymnasium as gym
from src.reward_monitors.minimal import *
from .common import *
import numpy as np
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics

class MinimalAcrobot(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action):
        return reach_goal_saturating(obs, 1.0)*100
    
def make_minimal_acrobot(max_steps_per_episode, idx, video_dir=None):
    def thunk():
        gym_env = gym.make("Acrobot-v1", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 10 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)
        return MinimalAcrobot(gym_env, max_steps_per_episode)
    
    return thunk
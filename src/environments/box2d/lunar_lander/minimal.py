import gymnasium as gym
from src.reward_monitors.minimal import *
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics 

class MinimalLunarLander(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int):
        super().__init__(env, max_steps_per_episode)

    def extract_completion(self, obs, action):
        return measure_progress(obs) * 100
    
def make_minimal_lunar_lander(max_steps_per_episode, idx, video_dir=None):
    def thunk():
        gym_env = gym.make("LunarLander-v3", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 10 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)
        return MinimalLunarLander(gym_env, max_steps_per_episode)
    
    return thunk
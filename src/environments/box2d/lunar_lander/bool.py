import gymnasium as gym

from src.reward_monitors.bool import *
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics 
from src.reward_monitors.config import RMConfig

def is_in_landing_zone(obs, landing_center=(0, 0), d_max=1.0, score_threshold=0.9):
    """must be within 0.1 euclidean distance to be in landing zone"""
    return landing_closeness(obs, landing_center, d_max) >= score_threshold


class BoolLunarLander(BoolRewardWrapper):
    def __init__(self, env, spec, max_steps_per_episode, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        fluents = {"reach_landing_zone": bool(is_in_landing_zone(obs)),
                "legs": bool(bool_legs_contact(obs)),
                "outside_viewport": bool(outside_viewport(obs))}
        return fluents

    def extract_completion(self, obs, action):
        return measure_progress(obs) * 100
    
def make_bool_lunar_lander(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = gym.make("LunarLander-v3", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 10 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)
        
        spec_rewards: List[RewardSpecPair] = [
            RewardSpecPair("F(G(reach_landing_zone))", 50),
            RewardSpecPair("F(legs)", 20),
            RewardSpecPair("F(G(outside_viewport))", -20),
            RewardSpecPair("F(G(true))", -1),
        ]                        
        return BoolLunarLander(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
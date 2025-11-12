from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics 
from src.reward_monitors.config import RMConfig

class LunarLander(QuantitativeRewardWrapper):
    def __init__(self, env, spec_rewards, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_rewards, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        return {"reach_landing_zone": landing_closeness(obs), 
                "legs": legs_contact_score(obs), 
                "upright": upright(obs),
                "angular_velocity": angular_velocity_score(obs),
                "soft_landing": soft_landing(obs),
                "outside_viewport": (outside_viewport(obs))
        }
    
    def extract_completion(self, obs, action):
        return measure_progress(obs) * 100

def make_quant_lunar_lander(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = gym.make("LunarLander-v3", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 25 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)

        spec_rewards: List[RewardSpecPair] = [
            RewardSpecPair("F(G(reach_landing_zone))", 50),
            RewardSpecPair("F(soft_landing)", 50),
            RewardSpecPair("F(G(outside_viewport))", -20),
            RewardSpecPair("F(G(true))", -1),
        ]               
        return LunarLander(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
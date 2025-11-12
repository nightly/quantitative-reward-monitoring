from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics 
from src.reward_monitors.config import RMConfig

class BipedalWalker(QuantitativeRewardWrapper):
    def __init__(self, env, spec_reward_pairs, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_reward_pairs, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        upright_sc = upright(obs)
        smooth_sc = smoothness(obs)
        return {"upright": upright_sc, "smooth": smooth_sc}
    
    def extract_completion(self, obs, action):
        return measure_progress(obs)*100
    
def make_quant_bipedal_walker(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = construct_base_gym(video_dir, idx)

        spec_rewards: List[RewardSpecPair] = [
            RewardSpecPair("G(upright)", 10),
            RewardSpecPair("G(smooth)", 10),
        ]         
        return BipedalWalker(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
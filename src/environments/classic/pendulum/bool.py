from src.reward_monitors.bool import *
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics 
from src.reward_monitors.config import RMConfig

class BoolPendulum(BoolRewardWrapper):
    def __init__(self, env, spec: RewardSpecPair, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        cos_t, sin_t, theta_dot = obs
        stabilised = True if theta_dot == 1 else False
        upright = True if cos_t == 1 else False
        return {"stabilised": stabilised, "upright": upright}
    
    def extract_completion(self, obs, action):
        return measure_progress(obs)*100
    
def make_bool_pendulum(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = construct_base_gym(video_dir, idx)
        # TODO
        spec_rewards: List[RewardSpecPair] = [
            RewardSpecPair("F(upright)", 25),
            RewardSpecPair("F(G(upright && stabilised))", 10),
            RewardSpecPair("F(G(true))", -1)
        ]
        return BoolPendulum(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
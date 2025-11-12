from src.reward_monitors.bool import *
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from src.reward_monitors.config import RMConfig

class BoolAcrobot(BoolRewardWrapper):
    def __init__(self, env, spec: RewardSpecPair, max_steps_per_episode: int, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)

    def extract_fluents(self, obs, action):
        fluents = {"reach_goal": False}
        if abs(1.0 - obs[0]) <= 0.05:
            fluents["reach_goal"] = True
        # if abs(0.5/2 - obs[0]) <= 0.05:
        #     fluents["reach_halfway"] = True
        return fluents
    
    def extract_completion(self, obs, action):
        return reach_goal_saturating(obs, 1.0)*100
    
def make_bool_acrobot(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = gym.make("Acrobot-v1", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 10 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)
        spec_rewards: List[RewardSpecPair] = [
                RewardSpecPair("F(reach_goal)", 50),
                RewardSpecPair("F(G(true))", -1)
        ]           
        return BoolAcrobot(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
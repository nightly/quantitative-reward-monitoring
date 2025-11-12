import gymnasium as gym
from src.reward_monitors.bool import *
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from src.reward_monitors.config import RMConfig

class BoolCartpole(BoolRewardWrapper):
    def __init__(self, env, spec, max_steps_per_episode, goal_pos=2, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)
        self.goal_pos = goal_pos

    def extract_fluents(self, obs, action):
        fluents = {"reach_goal": False, "balanced": False}
        if abs(self.goal_pos - obs[0]) <= 0.1:
            fluents["reach_goal"] = True
        if abs(obs[2]) <= 0.209:
            fluents["balanced"] = True

        return fluents

    def extract_completion(self, obs, action):
        return reach_goal(obs, 2)*100
    
def make_bool_cart_pole(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = gym.make("CartPole-v1", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 25 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)
        
        spec_rewards: List[RewardSpecPair] = [
                RewardSpecPair("F(G(reach_goal))", 10),
                RewardSpecPair("G(balanced)", 5)
        ]                   
        return BoolCartpole(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
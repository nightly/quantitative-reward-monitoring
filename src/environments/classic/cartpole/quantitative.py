from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from src.reward_monitors.config import RMConfig

class Cartpole(QuantitativeRewardWrapper):
    def __init__(self, env, spec_reward_triple, max_steps_per_episode: int, goal_pos = 2, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        """
        goal_pos (default 2) = how far the cart has to go for reach_goal to be set to 1
        It is useful in seeing how performance gap between cartpole quantitative and boolean diverges as goal_pos increases.
        """
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_reward_triple, max_steps_per_episode, config)
        self.goal_pos = goal_pos

    def extract_fluents(self, obs, action):
        goal_dist = abs(self.goal_pos - obs[0])
        reach_goal = max(0, 1 - (goal_dist/self.goal_pos))
        
        angle_val = abs(obs[2])
        balanced = (0.209 - angle_val) / 0.209 if angle_val <= 0.209 else 0
        return {"reach_goal": reach_goal, "balanced": balanced}
    
    def extract_completion(self, obs, action):
        return reach_goal(obs, 2)*100

def make_quant_cart_pole(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = gym.make("CartPole-v1", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 25 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)
        
        spec: List[RewardSpecPair] = [
                RewardSpecPair("F(G(reach_goal))", 10),
                RewardSpecPair("G(balanced)", 5)
        ] 
        return Cartpole(gym_env, spec, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
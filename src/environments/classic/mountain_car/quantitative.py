from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
from src.reward_monitors.config import RMConfig

class MountainCar(QuantitativeRewardWrapper):
    # goal_pos max = 0.5
    def __init__(self, env, spec_rewards, max_steps_per_episode, goal_pos= 0.5, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  False):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_rewards, max_steps_per_episode, config)
        self.goal_pos = goal_pos

    @staticmethod
    def velocity_toward_goal(obs, goal=0.5, max_speed=0.07):
        """
        Returns a score in [0,1] measuring if velocity is 'helpful' for reaching/staying near the goal.
        - If position < goal: encourage positive velocity (the more, the better).
        - If position >= goal: encourage near-zero velocity.
        """
        pos, vel = obs
        if pos >= goal:
            # We want the car to basically stop or not move much.
            # If vel=0 => score=1, if |vel| is at max => 0
            return max(0.0, 1.0 - abs(vel) / max_speed)
        else:
            # If we haven't reached the goal, any negative velocity is "bad" (score=0)
            if vel <= 0:
                return 0.0
            # If vel>0, normalize by max_speed
            raw_score = vel / max_speed  # range in (0..1) if vel <= max_speed
            return min(raw_score, 1.0)
    
    def extract_fluents(self, obs, action):
        return {"reach_goal": reach_goal(obs, self.goal_pos), 
                "velocity": MountainCar.velocity_toward_goal(obs)}
    
    def extract_completion(self, obs, action):
        return measure_progress(obs) * 100
    
def make_quant_mountain_car(max_steps_per_episode, idx, video_dir=None, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    def thunk():
        gym_env = gym.make("MountainCar-v0", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 25 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)

        spec_rewards: List[RewardSpecPair] = [
            RewardSpecPair("F(reach_goal)", 50),
            RewardSpecPair("F(velocity)", 25),
            # TODO: check this with F(G(reach_goal)) instead of F(reach_goal)
        ]       
        return MountainCar(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    return thunk
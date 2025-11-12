import gymnasium as gym
from src.reward_monitors.minimal import *
from .common import *
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
import numpy as np

class MinimalCartpole(MinimalRewardWrapper):
    def __init__(self, env, max_steps_per_episode: int, goal_pos = 2.0, tolerance = 0.1):
        super().__init__(env, max_steps_per_episode)
        self.goal_pos = goal_pos
        self.tolerance = tolerance
        self.x_threshold = float(self.env.unwrapped.x_threshold) # Should be 2.4

    def step(self, action):
        self.current_step += 1
        obs, _, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated or (self.current_step >= self.max_steps_per_episode)
        info["task_completion"] = -1

        # --- Base reward (CartPole default) ---
        reward = 0.0
        if not terminated:
            reward += 1.0

        # --- Additional proximity reward (up to +1) ---
        x = float(obs[0])
        dist = abs(self.goal_pos - x)

        # Full credit inside tolerance, then linear decay to 0 at x_threshold
        if dist <= self.tolerance:
            proximity = 1.0
        else:
            span = max(1e-6, self.x_threshold - self.tolerance)
            proximity = 1.0 - (dist - self.tolerance) / span
            proximity = float(np.clip(proximity, 0.0, 1.0))

        reward += proximity

        # Expose diagnostics
        info["goal_pos"] = self.goal_pos
        info["goal_dist"] = dist
        info["goal_proximity_reward"] = proximity
        
        if done:
            info["task_completion"] = self.extract_completion(obs, action)
        
        return obs, reward, terminated, truncated, info
    
    def extract_completion(self, obs, action):
        return reach_goal(obs, 2)*100
    
def make_minimal_cart_pole(max_steps_per_episode, idx, video_dir=None, goal_pos = 2.0, tolerance = 0.1):
    def thunk():
        gym_env = gym.make("CartPole-v1", render_mode="rgb_array")
        if video_dir != None and idx==0:
            gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 25 == 0)
        gym_env = RecordEpisodeStatistics(gym_env)
        return MinimalCartpole(gym_env, max_steps_per_episode, goal_pos, tolerance)
    return thunk
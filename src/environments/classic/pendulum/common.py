import gymnasium as gym
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
import numpy as np 
import math

# TODO: (low priority) - use args.gamma
def construct_base_gym(video_dir, idx, gamma=0.99):
    gym_env = gym.make("Pendulum-v1", render_mode="rgb_array")
    if video_dir != None and idx==0:
        gym_env = RecordVideo(gym_env, video_folder=video_dir, episode_trigger=lambda ep: ep % 25 == 0)
    env = RecordEpisodeStatistics(gym_env)
    # env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
    
    # env = gym.wrappers.ClipAction(env)
    # env = gym.wrappers.NormalizeObservation(env)
    # env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
    # env = gym.wrappers.NormalizeReward(env, gamma=gamma)
    # env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
    return env

def cos_upright_score(obs):
    """
    obs = [ cos_t, sin_t, theta_dot ]
    Returns 0 if upside-down (cos_t=-1), 1 if upright (cos_t=+1).
    Ignores angular velocity.
    """
    cos_t, sin_t, theta_dot = obs
    return (cos_t + 1.0) / 2.0  # maps [-1,1] to [0,1]

def stabilised(obs, max_speed=8.0):
    """
    Returns 1 when |theta_dot|=0 (completely still),
    and goes down to 0 when |theta_dot| reaches max_speed.
    """
    cos_t, sin_t, theta_dot = obs
    velocity = abs(theta_dot)
    # The bigger the velocity, the smaller the score
    score = 1.0 - (velocity / max_speed)
    # Clamp to [0, 1]
    return max(min(score, 1.0), 0.0)

def measure_progress(obs):
    return 0.5 * cos_upright_score(obs) + 0.5 * stabilised(obs)
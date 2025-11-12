import gymnasium as gym
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics
import numpy as np 

# TODO: (low priority) - use args.gamma
def construct_base_gym(video_dir, idx, gamma=0.99):
    gym_env = gym.make("BipedalWalker-v3", render_mode="rgb_array")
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

def parse_obs(obs):
    """
    Returns a tuple of 15 items:
      (hull_angle,
       hull_ang_vel,
       horizontal_vel, vertical_vel,
       hip1_angle, hip1_speed,
       knee1_angle, knee1_speed, leg1_contact,
       hip2_angle, hip2_speed,
       knee2_angle, knee2_speed, leg2_contact,
       lidar_values_list)
    """
    hull_angle      = obs[0]
    hull_ang_vel    = obs[1]
    horizontal_vel  = obs[2]
    vertical_vel    = obs[3]
    hip1_angle      = obs[4]
    hip1_speed      = obs[5]
    knee1_angle     = obs[6]
    knee1_speed     = obs[7]
    leg1_contact    = obs[8]
    hip2_angle      = obs[9]
    hip2_speed      = obs[10]
    knee2_angle     = obs[11]
    knee2_speed     = obs[12]
    leg2_contact    = obs[13]
    lidar_values    = obs[14:24]  # 10 floats
    
    return (
        hull_angle,
        hull_ang_vel,
        horizontal_vel,
        vertical_vel,
        hip1_angle,
        hip1_speed,
        knee1_angle,
        knee1_speed,
        leg1_contact,
        hip2_angle,
        hip2_speed,
        knee2_angle,
        knee2_speed,
        leg2_contact,
        lidar_values,
    )

def reach_goal(x_pos, x_goal=100.0):
    """
    1 at x_pos >= x_goal, linearly down to 0 at x_pos=0.
    If the walker can go well beyond 100, clamp the score at 1.
    """
    raw_score = x_pos / x_goal
    return max(min(raw_score, 1.0), 0.0)

def upright(obs, max_angle=0.4):
    """
    1 if hull_angle=0, linearly down to 0 at |hull_angle|>= max_angle.
    """
    (hull_angle, hull_ang_vel, horiz_vel, vert_vel,
    hip1_angle, hip1_speed, knee1_angle, knee1_speed, leg1_contact,
    hip2_angle, hip2_speed, knee2_angle, knee2_speed, leg2_contact,
    lidar_vals) = parse_obs(obs)

    raw = 1.0 - abs(hull_angle)/max_angle
    return max(min(raw, 1.0), 0.0)

def smoothness(obs):
    """
    Score in [0,1] measuring how close `horiz_vel` (scaled in [-1..+1])
    is to some target (default ~0.12), which roughly corresponds 
    to ~1.0 m/s in real units.
    
    1.0 -> if horiz_vel == 0.12
    0.0 -> if difference from 0.12 is >= 0.1
    """
    (hull_angle, hull_ang_vel, horiz_vel, vert_vel,
     hip1_angle, hip1_speed, knee1_angle, knee1_speed, leg1_contact,
     hip2_angle, hip2_speed, knee2_angle, knee2_speed, leg2_contact,
     lidar_vals) = parse_obs(obs)
    
    v_target = 0.12
    v_tolerance = 0.1
    diff = abs(horiz_vel - v_target)
    
    # raw_score = 1 - (diff / v_tolerance), then clamp to [0,1]
    raw_score = 1.0 - diff / v_tolerance
    smooth_score = max(min(raw_score, 1.0), 0.0)
    
    return smooth_score

def measure_progress(obs):
    return upright(obs) * 0.5 + smoothness(obs) * 0.5

# TODO: could consider foot contact score, in alternation (non-Markovian)
# TODO: why no fall over?

import gymnasium as gym
from src.reward_monitors.bool import *
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig 

class BoolTaxi(BoolRewardWrapper):
    def __init__(self, env, spec: RewardSpecPair, max_steps_per_episode, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec, max_steps_per_episode, config)
        self.last_obs = None

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self.last_obs = obs
        return obs, reward, terminated, truncated, info

    def extract_fluents(self, obs, action):
        taxi_row, taxi_col, passenger_location, destination = decode(obs)
        
        no_movement = (obs == self.last_obs)
        hit_wall = no_movement and action in {0,1,2,3}  # only when trying to move

        act_pick_up = True if action == 4 else False 
        act_drop_off = True if action == 5 else False 
        has_passenger = True if passenger_location == 4 else False
        reach_goal = obs == 410
        at_destination = True if (taxi_col == 0 and taxi_row == 4) else False
        at_passenger = True if (taxi_col == 4 and taxi_row == 0) else False

        return {"reach_goal": reach_goal, "act_pick_up": act_pick_up,  "act_drop_off": act_drop_off, 
                "has_passenger": has_passenger, "hit_wall": hit_wall, "at_destination": at_destination,
                "at_passenger": at_passenger,
        }    
    
    def extract_completion(self, obs, action) -> float:
        return (goal_dist(obs, action) * 100)
    
    def reset(self, **kwargs):
        self.last_obs = None
        return super().reset(**kwargs)
    
def make_bool_taxi(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env =  gym.make("Taxi-v3", render_mode=render_mode)
    timer = None
    
    if record_timing:
        timer = Timer()
        timer.start()

    spec_rewards: List[RewardSpecPair] = [
        RewardSpecPair("F(reach_goal)", 100),
        RewardSpecPair("F(at_passenger)", 30),

        RewardSpecPair("G(F(hit_wall))", -50),
        RewardSpecPair("F(G(act_drop_off && !has_passenger))", -50),
        RewardSpecPair("F(G(act_drop_off && !at_destination))", -25),
        RewardSpecPair("F(G(act_pick_up && !at_passenger))", -25),
        
        RewardSpecPair("G(true)", -1)
    ]      
    env = BoolTaxi(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
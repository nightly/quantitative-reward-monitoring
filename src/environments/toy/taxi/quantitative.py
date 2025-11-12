from src.reward_monitors.quantitative import *
import numpy as np
from .common import *
from src.core.timer import *
from src.reward_monitors.config import RMConfig

class Taxi(QuantitativeRewardWrapper):
    def __init__(self, env, spec_rewards, max_steps_per_episode: int, *, use_safety = False,
                 safety_zeta = -999, non_markovian =  True):
        config = RMConfig(use_safety, safety_zeta, non_markovian)
        super().__init__(env, spec_rewards, max_steps_per_episode, config)
        self.last_obs = None

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self.last_obs = obs
        return obs, reward, terminated, truncated, info
 
    @staticmethod
    def reach_passenger(obs, action):
        taxi_row, taxi_col, passenger_location, destination = decode(obs)
        has_passenger = True if passenger_location == 4 else False
        passenger_row, passenger_col = 0, 4
        max_distance = 8
        
        if has_passenger:
            ret = 1.0
        else:
            # distance_to_passenger = abs(taxi_row - passenger_row) + abs(taxi_col - passenger_col)
            # ret = (1 - (distance_to_passenger/max_distance))
            # Give higher score to smaller distance: via (1-). E.g. 0.9 distance away, our progress is 0.1, not 0.9
            ret = reach_walls_included(obs, passenger_col, passenger_row)

        return ret

    @staticmethod
    def reach_destination(obs, action):
        taxi_row, taxi_col, passenger_location, destination = decode(obs)
        dest_row, dest_col = 4, 0
        max_distance = 8

        if passenger_location == 1:
            ret = 0
        elif obs == 410:
            ret = 1.0
        else:
            # distance_to_dest = abs(taxi_row - dest_row) + abs(taxi_col - dest_col)
            # ret = (1 - (distance_to_dest / max_distance))
            ret = reach_walls_included(obs, dest_col, dest_row)

        return ret

    def extract_fluents(self, obs, action):
        taxi_row, taxi_col, passenger_location, destination = decode(obs)
       
        # hit_wall = obs == self.last_obs
        # act_pick_up = True if action == 4 else False 
        # act_drop_off = True if action == 5 else False 
        # has_passenger = True if passenger_location == 4 else False
        # at_destination = True if (taxi_col == 0 and taxi_row == 4) else False

        # # reach_goal = goal_dist(obs, action)

        # return {"reach_passenger": Taxi.reach_passenger(obs, action),
        #         "at_destination": at_destination,
        #          "reach_destination": Taxi.reach_destination(obs, action),
        #          "act_pick_up": act_pick_up,  "act_drop_off": act_drop_off, 
        #          "has_passenger": has_passenger, "hit_wall": hit_wall}

        # Using boolean here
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
                "at_passenger": at_passenger, "reach_passenger": Taxi.reach_passenger(obs, action),
                "reach_destination": Taxi.reach_destination(obs, action),
        }    
    
    def extract_completion(self, obs, action) -> float:
        return (goal_dist(obs, action) * 100)
    
    def reset(self, **kwargs):
        self.last_obs = None
        return super().reset(**kwargs)
    
def make_quant_taxi(max_steps_per_episode, record_timing=True, *, use_safety = False,
                   safety_zeta = -999, non_markovian =  True, render_mode="rgb_array"):
    gym_env: gym.Env = gym.make("Taxi-v3", render_mode=render_mode)
    timer = None

    if record_timing:
        timer = Timer()
        timer.start()
    
    # as bool
    spec_rewards: List[RewardSpecPair] = [
        RewardSpecPair("F(G(reach_goal))", 100),
        RewardSpecPair("F(at_passenger)", 30), # try with quant

        RewardSpecPair("G(F(hit_wall))", -50),
        RewardSpecPair("F(G(act_drop_off && !has_passenger))", -50),
        RewardSpecPair("F(G(act_drop_off && !at_destination))", -25),
        RewardSpecPair("F(G(act_pick_up && !at_passenger))", -25),
        
        RewardSpecPair("F(G(true))", -1)
    ]  

    # as quant
    # spec_rewards: List[RewardSpecPair] = [
    #     RewardSpecPair("reach_passenger U reach_destination", 250),
    #     RewardSpecPair("G(F((has_passenger || reach_passenger) && (at_destination || reach_destination)))", 200),
    #     RewardSpecPair("G(F(at_destination && act_drop_off))", 100),
    #     #RewardSpecPair("G(F(has_passenger || reach_passenger))", 100),
    #     RewardSpecPair("G(F(hit_wall))", -50),
    #     RewardSpecPair("G(F(act_drop_off && !has_passenger))", -50),
    #     RewardSpecPair("G(F(act_pick_up && !at_passenger))", -25),
    #     RewardSpecPair("G(F(act_drop_off && !at_destination))", -25),
    #     RewardSpecPair("F(G(true))", -1)
    # ]

    env = Taxi(gym_env, spec_rewards, max_steps_per_episode, use_safety=use_safety,
                   safety_zeta = safety_zeta, non_markovian = non_markovian)

    if record_timing:
        timer.stop()
        return (env, timer.elapsed_ms)
    else:
        return env
    
    # add something like delivered passenger
import numpy as np 

def reach_goal(obs, milestone_pos=0.5):
    # 0.5 should cause episode termination
    min_pos = -1.2
    # distance from milestone in the space [min_pos, milestone_pos]
    if obs[0] <= min_pos:
        return 0.0
    dist_covered = obs[0] - min_pos
    total_dist   = milestone_pos - min_pos
    progress     = dist_covered / total_dist
    return np.clip(progress, 0.0, 1.0)

def measure_progress(obs):
    return reach_goal(obs, 0.5)

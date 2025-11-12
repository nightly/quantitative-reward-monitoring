from src.environments.core.bfs import *

def find_pos(obs):
    # current_row * ncols + current_col
    x = obs % 4
    y = obs // 4
    return (x, y)

holes = {
    (0, 3),
    (1, 1),
    (3, 1),
    (3, 2),
}
def dist_holes_included(obs, action, goal_x, goal_y):
    pass 

def dist_to_goal(x, y):
    """
    Negative Manhattan distance in [0,1] - 1 as you are closer, drops towards 0 as further away
    Max Manhattan Distance = 3 (based on grid size), goal pos is at (3,3)
    """
    return (6 - abs(x-3) - abs(y-3))/6

max_lake_dist = 6
def bfs_dist(x, y):
    return core_reach_target(x, y, 3, 3, holes, 4, 4, max_lake_dist)

def eval_completion(obs):
    if obs in [5,7,11,12]:
        return 0
    x, y = find_pos(obs)
    return bfs_dist(x, y)
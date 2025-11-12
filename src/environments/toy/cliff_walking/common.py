from src.environments.core import *

def find_pos(obs):
    # 12 number of columns
    x = obs % 12
    y = obs // 12
    return (x, y)

# @DeprecationWarning
# def reach_manhattan_dist_to_goal(x, y):
#     """
#     This is based on Manhattan distance to the goal (11, 3), as we use no diagonal movement.
#     Note that, the max Manhattan distance is 14.
#     return - dist: scaled between [0, 1]
#     """
#     dist = (14 - abs(x-11) - abs(y-3))/14
#     return dist

# walls in (x, y)
walls = {
    (1, 3),
    (2, 3),
    (3, 3),
    (4, 3),
    (5, 3),
    (6, 3),
    (7, 3),
    (8, 3),
    (9, 3),
    (10, 3),
}
    
def goal_bfs_dist(x, y, goal_x, goal_y):
    MAX_BFS_DIST = 20
    return core_reach_target(
        start_x=x, start_y=y,
        goal_x=goal_x,  goal_y=goal_y,
        walls=walls,
        max_x=12,
        max_y=4, 
        max_dist=MAX_BFS_DIST
    )

def eval_completion(obs):
    if obs in [36 , 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]:
        return 0
    x, y = find_pos(obs)
    return goal_bfs_dist(x, y, 11, 3)
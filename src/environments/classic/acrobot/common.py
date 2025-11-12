import math 

def tip_height(obs):
    cos_theta1 = obs[0]
    sin_theta1 = obs[1]
    cos_theta2 = obs[2]
    sin_theta2 = obs[3]
    
    # Use the cosine addition formula:
    # cos(theta1 + theta2) = cos(theta1)*cos(theta2) - sin(theta1)*sin(theta2)
    cos_theta1_plus_theta2 = cos_theta1 * cos_theta2 - sin_theta1 * sin_theta2

    tip_height = -cos_theta1 - cos_theta1_plus_theta2
    return tip_height

def get_tip_position(obs, l1=1.0, l2=1.0):
    """
    Computes the Acrobot tip (end-effector) position (x_tip, y_tip). 
    l1 and l2 are the link lengths, which are 1.
    obs = [
        cos(theta1), sin(theta1),
        cos(theta2), sin(theta2),
        theta1_dot,  theta2_dot
    ]
    """
    c1, s1, c2, s2, w1, w2 = obs

    # Angle-sum for theta1 + theta2
    s12 = s1 * c2 + c1 * s2   # sin(theta1 + theta2)
    c12 = c1 * c2 - s1 * s2   # cos(theta1 + theta2)

    # Forward kinematics
    x_tip = l1 * s1 + l2 * s12
    y_tip = -l1 * c1 - l2 * c12

    return (x_tip, y_tip)

def reach_goal_tip_height(obs, goal_height=1.0):
    y_tip = tip_height(obs)
    # distance from the goal height
    goal_dist = abs(goal_height - y_tip)
    if goal_dist <= goal_height:
        return (goal_height - goal_dist) / goal_height
    else:
        return 0.0
    
def reach_goal_saturating(obs, goal_height=1.0):
    # Works for above 1.0 height - although env terminates there anyway
    y_tip = tip_height(obs)
    # Clamp y_tip between 0 and goal_height
    y_clamped = min(max(y_tip, 0.0), goal_height)
    return y_clamped / goal_height

def get_tip_velocity(obs, l1=1.0, l2=1.0):
    """
    Computes the Acrobot tip velocity (dx_tip, dy_tip).
    obs = [
        cos(theta1), sin(theta1),
        cos(theta2), sin(theta2),
        theta1_dot,  theta2_dot
    ]
    l1, l2 are link lengths
    """
    c1, s1, c2, s2, w1, w2 = obs
    
    # sin(theta1 + theta2), cos(theta1 + theta2)
    s12 = s1 * c2 + c1 * s2
    c12 = c1 * c2 - s1 * s2
    
    dx_tip = l1 * c1 * w1 + l2 * c12 * (w1 + w2)
    dy_tip = l1 * s1 * w1 + l2 * s12 * (w1 + w2)
    
    return (dx_tip, dy_tip)

def upward_velocity_reward(obs, max_vel=2.0):
    """
    Returns a reward in [0,1] based on upward tip velocity.
    - If dy_tip <= 0, return 0 (no upward motion).
    - If dy_tip >= max_vel, return 1.
    - Otherwise return a linear fraction in between.

    Note that max_vel=2.0 is a guess of reasonable max upwards velocity.
    """
    dx_tip, dy_tip = get_tip_velocity(obs)
    if dy_tip <= 0:
        return 0.0
    else:
        return min(dy_tip / max_vel, 1.0)
    
# Why velocity reward if we are at top anyways?
# 
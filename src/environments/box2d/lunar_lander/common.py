import math 

def landing_closeness(obs, landing_center=(0, 0), d_max=1.0):
    """
        d_max (float): The maximum distance at which the score is 0.
    """
    x, y = obs[0], obs[1]
    x_center, y_center = landing_center
    d = math.sqrt((x - x_center)**2 + (y - y_center)**2)
    # Ensure the score is between 0 and 1
    score = max(0, 1 - d / d_max)
    return score

def legs_contact_score(obs):
    """
    Returns a value in [0,1].
    0 if no legs, 0.5 if one leg, 1 if both legs contact ground.
    """
    x, y, vx, vy, angle, angular_vel, left_leg, right_leg = obs
    total_legs = left_leg + right_leg  # each is 0 or 1
    return total_legs / 2.0  # => 0, 0.5, or 1

def bool_legs_contact(obs):
    x, y, vx, vy, angle, angular_vel, left_leg, right_leg = obs
    if left_leg == 1 and right_leg == 1:
        return True
    return False

def outside_viewport(obs):
    if obs[1] > 1:
        return True
    else:
        return False
    
def upright(obs, max_angle=0.4):
    """
    Produces a 0-1 metric for how upright the lander is.
      - If angle=0 (perfectly upright), score = 1.
      - If |angle|>= max_angle, score = 0.
      - If 0<|angle|<max_angle, linearly decreases from 1 to 0.
    """
    x, y, vx, vy, angle, angular_vel, llc, rlc = obs
    raw_score = 1.0 - abs(angle)/max_angle
    return max(min(raw_score, 1.0), 0.0)

def angular_velocity_score(obs, max_angular_vel=2.0):
    """
    Produces a 0-1 metric for how slowly the lander is rotating.
    At landing, we want this to be close to 0, and output 1 from this function.
      - If angular_vel=0, score = 1.
      - If |angular_vel|>= max_angular_vel, score = 0.
      - If 0<|angular_vel|<max_angular_vel, linearly decreases from 1 to 0.
    """
    x, y, vx, vy, angle, angular_vel, llc, rlc = obs
    av = abs(angular_vel)
    raw_score = 1.0 - av / max_angular_vel
    return max(min(raw_score, 1.0), 0.0)

def soft_landing(obs):
    """
    Activates a score of 0 to 1 when we are near landing time.
    """
    dist_to_landing = landing_closeness(obs)
    if dist_to_landing >= 0.9: # Must be near landing, as checking angles/angular velocity is not useful otherwise
        return dist_to_landing * 0.33 + upright(obs) * 0.33 + angular_velocity_score(obs) * 0.33
    else:
        return 0 

def measure_progress(obs):
    return landing_closeness(obs) * 0.4 + legs_contact_score(obs) * 0.2 + upright(obs) * 0.2 + angular_velocity_score(obs) * 0.2

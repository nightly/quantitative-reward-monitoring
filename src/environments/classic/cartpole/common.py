def reach_goal(obs, goal_pos=2):
    goal_dist = abs(goal_pos - obs[0])
    reach_goal = max(0, 1 - (goal_dist/goal_pos))
    
    angle_val = abs(obs[2])
    balanced = (0.209 - angle_val) / 0.209 if angle_val <= 0.209 else 0
    
    return (reach_goal * 0.5) + (balanced * 0.5)
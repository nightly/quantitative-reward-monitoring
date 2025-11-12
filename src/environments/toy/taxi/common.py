from collections import deque

# TODO: verify max_distance

# row, col
walls = [
    ((3,3), (3,2)),
    ((4,3), (4,2)),
    ((1,2), (1,1)),
    ((0,2), (0,1)),
    ((3,1), (3,0)),
    ((4,1), (4,0)),
]

def decode(i):
    destination = i % 4
    i //= 4

    passenger_location = i % 5
    i //= 5

    taxi_col = i % 5
    i //= 5

    taxi_row = i
    assert 0 <= taxi_row < 5, "Taxi row out of range"

    return taxi_row, taxi_col, passenger_location, destination

# We need both directions, e.g. (0,4)(1,4) should also have (1,4)(0,4)
blocked_edges = {
    edge
    for wall in walls
    for edge in [wall, wall[::-1]]
}

def bfs_taxi_with_walls(
    start_row, start_col,
    goal_row, goal_col,
    blocked_edges
):
    """
    Returns the BFS distance from (start_row, start_col) to (goal_row, goal_col)
    on a 5x5 Taxi board, skipping transitions in `blocked_edges`.
    If no path exists, returns -1.
    """
    # If already at goal
    if (start_row, start_col) == (goal_row, goal_col):
        return 0

    queue = deque([((start_row, start_col), 0)])  # ((row,col), distance)
    visited = {(start_row, start_col)}
    
    directions = [(0,1),(0,-1),(1,0),(-1,0)]  # right, left, down, up

    while queue:
        (r, c), dist = queue.popleft()
        
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            
            # Stay within the 5x5 grid
            if 0 <= nr < 5 and 0 <= nc < 5:
                
                # Check for a blocked edge
                if ((r, c), (nr, nc)) in blocked_edges:
                    continue  # There's a wall here; skip
                
                # If not visited
                if (nr, nc) not in visited:
                    # Check if we reached goal
                    if (nr, nc) == (goal_row, goal_col):
                        return dist + 1
                    visited.add((nr, nc))
                    queue.append(((nr, nc), dist + 1))
                    
    # No path found
    return -1

def reach_walls_included(obs, dest_col, dest_row, blocked_edges=blocked_edges, max_dist=10):
    """
    Returns a score in [0,1] reflecting how close we are to (dest_row,dest_col).
      - 1.0 if we are already at the destination
      - 0.0 if unreachable
      - Else 1 - (distance / max_dist), clipped at 0
    """
    taxi_row, taxi_col, passenger_location, destination = decode(obs)

    d = bfs_taxi_with_walls(
        taxi_row, taxi_col, dest_row, dest_col, blocked_edges
    )
    if d == -1:
        return 0.0  # unreachable
    elif d == 0:
        return 1.0  # already at goal
    else:
        score = 1.0 - (d / float(max_dist))
        return max(score, 0.0)

def reach_manhattan_dist(obs, goal_col, goal_row):
    """
    Returns: 0 = far from goal, 1 = at goal
    """
    # TODO
    pass 

def is_passenger_delivered(obs, action):
    taxi_row, taxi_col, passenger_location, destination = decode(obs)
    if passenger_location == 2 and taxi_row == 4 and taxi_col == 0:
        return True
    return False
    
def goal_dist(obs, action):
    taxi_row, taxi_col, passenger_location, destination = decode(obs)
    # First 0.5 - based on collecting passenger or calculating distance to passenger
    has_passenger = True if passenger_location == 4 else False
    passenger_row, passenger_col = 0, 4
    dest_row, dest_col = 4, 0
    
    if obs == 410:  # Special state meaning passenger delivered successfully
        return 1
    
    if has_passenger:
        first = 0.5
    else:
        # distance_to_passenger = abs(taxi_row - passenger_row) + abs(taxi_col - passenger_col)
        # first = 0.5 * (1 - (distance_to_passenger/max_distance))
        # Give higher score to smaller distance: via (1-). E.g. 0.9 distance away, our progress is
        #  only 0.1 * 0.5 = 0.05, not 0.45
        first = 0.5 * (reach_walls_included(obs, passenger_col, passenger_row))

    # Second 0.5 - based on dropoff or calculating distance to dropoff
    if passenger_location in (2, 4):   # Passenger picked up but not delivered yet
        # distance_to_dest = abs(taxi_row - dest_row) + abs(taxi_col - dest_col)
        # second = 0.5 * (1 - (distance_to_dest / max_distance))
        
        # Reaching end tile is worth 25% of the 50%
        second = 0.25 * (reach_walls_included(obs, dest_col, dest_row))

        # Delivering is worth the last 25% of the 50%
        if is_passenger_delivered(obs, action):
            second = second + 0.25
    else:
        second = 0  # No points for approaching drop-off before pickup

    return first + second
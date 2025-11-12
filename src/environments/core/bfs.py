from collections import deque

def _bfs_distance(start_x, start_y, goal_x, goal_y, walls, max_x, max_y):
    """
    Returns BFS distance on a grid where x in [0..max_x-1], y in [0..max_y-1].
    walls is a set of impassable (x,y) positions.
    Assumes walls is a dict of tuples (x, y)
    Returns -1 if no path exists.
    """
    # If start is already the goal
    if (start_x, start_y) == (goal_x, goal_y):
        return 0
    
    queue = deque([((start_x, start_y), 0)])  # ((x, y), distance)
    visited = {(start_x, start_y)}
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # right, left, up, down

    while queue:
        (x, y), dist = queue.popleft()

        for dx, dy in directions:
            nx, ny = x + dx, y + dy

            # Stay within [0..11] for x, [0..3] for y
            if 0 <= nx < max_x and 0 <= ny < max_y:
                # Skip walls and visited
                if (nx, ny) not in walls and (nx, ny) not in visited:
                    if (nx, ny) == (goal_x, goal_y):
                        return dist + 1
                    visited.add((nx, ny))
                    queue.append(((nx, ny), dist + 1))

    # No path found
    return -1

def core_reach_target(start_x, start_y, goal_x, goal_y, walls, max_x, max_y, max_dist=20):
    """
    Returns a 0..1 measure of how close (start_x,start_y) is to (goal_x,goal_y),
    using BFS distance. 0.0 => no path, 1.0 => already at goal.
    """
    d = _bfs_distance(start_x, start_y, goal_x, goal_y, walls, max_x, max_y)
    if d == -1:
        return 0.0  # unreachable
    elif d == 0:
        return 1.0  # already at goal
    else:
        # Scale distance to [0..1]
        score = 1.0 - (d / float(max_dist))
        return max(score, 0.0)
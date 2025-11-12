from collections import deque

def _bfs_farthest(start, walls, max_x, max_y):
    """Internal helper - one BFS that returns the farthest reachable cell & distance."""
    queue = deque([start])
    dist = {start: 0}
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    farthest = start

    while queue:
        x, y = queue.popleft()
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < max_x and 0 <= ny < max_y and (nx, ny) not in walls and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(x, y)] + 1
                queue.append((nx, ny))
                # keep track of the cell with the greatest distance so far
                if dist[(nx, ny)] > dist[farthest]:
                    farthest = (nx, ny)

    return farthest, dist[farthest]


def max_bfs_distance(walls, max_x, max_y):
    """Return the length of the **longest shortest path** in the grid (its diameter).
    max_x and max_y is exclusive, e.g. 4 means coordinates {0, 1, 2, 3}

    The function runs two linear-time BFS passes (often called the *two-pass* or
    *tree-diameter* trick):
      1.  Start from an arbitrary walkable cell *a*;
      2.  BFS to find the cell *b* farthest from *a*;
      3.  BFS again from *b*. The greatest distance you encounter is the grid's
          diameter.

    If the whole grid is blocked (no walkable cell), the function returns -1.
    """
    # Locate any non‑wall cell to start from
    start = None
    for x in range(max_x):
        for y in range(max_y):
            if (x, y) not in walls:
                start = (x, y)
                break
        if start is not None:
            break

    if start is None:
        return -1  # every cell is a wall – nothing reachable at all

    # First BFS – get the farthest cell from *start*
    a, _ = _bfs_farthest(start, walls, max_x, max_y)
    # Second BFS – the distance from *a* to its farthest cell is the diameter
    _, diameter = _bfs_farthest(a, walls, max_x, max_y)
    return diameter

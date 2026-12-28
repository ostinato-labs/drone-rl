"""Grid planners on a 50 m square. Coordinates are (x, y) cell indices."""

from heapq import heappop, heappush
from math import dist, sqrt

SIZE = 25
CELL = 2.0
HOME = (2, 22)
PLANNERS = ("astar4", "astar8", "dijkstra8", "shortcut")
ROUTE_PLANNERS = ("astar8", "dijkstra8", "theta", "ppo")
ALL_PLANNERS = PLANNERS + ("theta", "ppo")
CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL = ((1, 1), (-1, 1), (-1, -1), (1, -1))
SQRT2 = sqrt(2)


def grid_path(start, goal, blocked, planner, *, visible=None):
    """Grid search or Basic Theta*. Theta* tests the parent's visibility during relaxation."""
    theta = planner == "theta"
    if theta and visible is None:
        raise ValueError("Theta* needs a line-of-sight test")
    if not theta and planner not in PLANNERS:
        raise ValueError(f"Unknown planner {planner}")
    if start in blocked or goal in blocked:
        raise ValueError("Blocked endpoint")
    eight = theta or planner in ("astar8", "dijkstra8")
    moves = CARDINAL + DIAGONAL if eight else CARDINAL

    def heuristic(point):
        if planner == "dijkstra8":
            return 0
        if theta:
            return dist(point, goal)
        x, y = abs(point[0] - goal[0]), abs(point[1] - goal[1])
        return x + y + (SQRT2 - 2) * min(x, y) if eight else x + y

    queue = [(0, 0, start, 0)]
    parent = {start: None}
    cost = {start: 0}
    while queue:
        _, _, pos, g = heappop(queue)
        if g > cost[pos]:
            continue
        if pos == goal:
            path = []
            while pos is not None:
                path.append(pos)
                pos = parent[pos]
            return path[::-1]
        x, y = pos
        for dx, dy in moves:
            nx, ny = nxt = (x + dx, y + dy)
            if not (0 <= nx < SIZE and 0 <= ny < SIZE) or nxt in blocked:
                continue
            if dx and dy and ((nx, y) in blocked or (x, ny) in blocked):
                continue
            new_cost = g + (SQRT2 if dx and dy else 1)
            via = pos
            if theta:
                ancestor = parent[pos]
                if ancestor is not None and visible(ancestor, nxt):
                    via = ancestor
                    new_cost = cost[via] + dist(via, nxt)
                elif not visible(pos, nxt):
                    continue
            if new_cost < cost.get(nxt, float("inf")) - 1e-10:
                cost[nxt] = new_cost
                parent[nxt] = via
                h = heuristic(nxt)
                heappush(queue, (new_cost + h, h, nxt, new_cost))
    raise ValueError("Unreachable goal")


def astar(start, goal, blocked):
    """Original 4-connected A* with Manhattan heuristic."""
    return grid_path(start, goal, blocked, "astar4")


def turns(path):
    """Remove only redundant straight-line vertices, without shortening any path."""
    for a, b, c in zip(path, path[1:], path[2:]):
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):
            yield b
    if len(path) > 1:
        yield path[-1]

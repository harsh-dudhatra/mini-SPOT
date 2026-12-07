"""Shortest path on the cost map: Dijkstra, or A* (same path, searches towards the goal first).

Grid cells, 8 neighbours. Moving from cell a to b costs  step length x (cost[a] + cost[b]) / 2,
so the path prefers cheap cells (away from obstacles). inf = impassable.
"""
import heapq
import math

import numpy as np

_NEIGHBOURS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
               (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


def nearest_free(cost, cell, max_cells=20):
    """The closest passable cell to `cell` (itself if passable), or None."""
    n0, n1 = cost.shape
    i0, j0 = cell
    for r in range(max_cells + 1):
        best = None
        for i in range(i0 - r, i0 + r + 1):
            for j in (j0 - r, j0 + r) if abs(i - i0) != r else range(j0 - r, j0 + r + 1):
                if 0 <= i < n0 and 0 <= j < n1 and np.isfinite(cost[i, j]):
                    d = (i - i0) ** 2 + (j - j0) ** 2
                    if best is None or d < best[0]:
                        best = (d, (i, j))
        if best:
            return best[1]
    return None


def plan_path(cost, start, goal, method="astar", escape_cells=8):
    """cost: 2D array (inf = blocked); start, goal: (i, j) cells.

    Returns (list of cells from start to goal, total cost), or (None, inf) if there is no way.
    - If the robot itself stands in a blocked cell (pressed against an obstacle), the cells within
      `escape_cells` of it get a high but finite cost, so it can still get out.
    - If the goal is blocked (person next to a wall), the nearest passable cell is used instead.
    """
    n0, n1 = cost.shape
    if not (0 <= start[0] < n0 and 0 <= start[1] < n1):
        return None, math.inf
    cost = cost.copy()
    if not np.isfinite(cost[start]):
        i, j = start
        sl = (slice(max(i - escape_cells, 0), i + escape_cells + 1),
              slice(max(j - escape_cells, 0), j + escape_cells + 1))
        block = cost[sl]
        block[~np.isfinite(block)] = 50.0
    goal = (min(max(goal[0], 0), n0 - 1), min(max(goal[1], 0), n1 - 1))
    if not np.isfinite(cost[goal]):
        goal = nearest_free(cost, goal)
        if goal is None:
            return None, math.inf

    c = cost.tolist()                                  # plain lists: faster in the inner loop
    astar = method == "astar"
    gi, gj = goal
    min_cost = 1.0

    def h(i, j):
        if not astar:
            return 0.0
        di, dj = abs(i - gi), abs(j - gj)
        return min_cost * (max(di, dj) + (math.sqrt(2) - 1) * min(di, dj))

    dist = {start: 0.0}
    parent = {}
    heap = [(h(*start), 0.0, start)]
    done = set()
    while heap:
        _, g, cell = heapq.heappop(heap)
        if cell in done:
            continue
        if cell == goal:
            path = [cell]
            while cell in parent:
                cell = parent[cell]
                path.append(cell)
            return path[::-1], g
        done.add(cell)
        i, j = cell
        ci = c[i][j]
        for di, dj, step in _NEIGHBOURS:
            a, b = i + di, j + dj
            if 0 <= a < n0 and 0 <= b < n1:
                cb = c[a][b]
                if cb == math.inf or (a, b) in done:
                    continue
                ng = g + step * (ci + cb) / 2
                if ng < dist.get((a, b), math.inf):
                    dist[(a, b)] = ng
                    parent[(a, b)] = cell
                    heapq.heappush(heap, (ng + h(a, b), ng, (a, b)))
    return None, math.inf

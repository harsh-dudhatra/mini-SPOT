"""Occupancy grid around the robot, in the odometry frame.

  * Every camera frame: cells the camera sees as free are erased, cells with at least `min_points`
    obstacle points are stamped with the current time (single stray depth points are ignored).
  * A cell counts as occupied for `decay_s` seconds after it was last seen -> old obstacles and
    smears from odometry drift fade away on their own.
  * The grid is a window of `size_m` x `size_m` that re-centres on the robot when it walks away
    from the middle, so it never needs a map of the whole building.
  * cost_map(): obstacles grown by the robot's radius + margin (impassable) and a soft cost band
    around them, so paths keep a little distance (e.g. go through the middle of a doorway).
"""
import numpy as np


class OccupancyGrid:
    def __init__(self, size_m=6.0, res=0.05, decay_s=10.0, min_points=3):
        self.res = res
        self.min_points = min_points        # points needed in one cell in one frame (rejects depth noise)
        self.n = int(round(size_m / res))
        self.decay_s = decay_s
        self.last_hit = np.full((self.n, self.n), -np.inf)     # [ix, iy]
        self.origin = np.array([-size_m / 2, -size_m / 2])     # world xy of cell (0, 0)'s corner
        c = (np.arange(self.n) + 0.5) * res
        self._cx, self._cy = np.meshgrid(c, c, indexing="ij")  # cell centres relative to origin
        self._offset_cache = {}

    # ------------------------------------------------------------ coordinates
    def to_cell(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / self.res).astype(int)
        return ij

    def to_world(self, ij):
        return self.origin + (np.asarray(ij, float) + 0.5) * self.res

    def inside(self, ij):
        ij = np.asarray(ij)
        return np.all((ij >= 0) & (ij < self.n), axis=-1)

    def recenter(self, xy, slack=0.25):
        """Shift the window (whole cells) if the robot is more than slack*size from the middle."""
        size = self.n * self.res
        centre = self.origin + size / 2
        if np.all(np.abs(np.asarray(xy) - centre) < slack * size):
            return
        shift = np.round((np.asarray(xy) - centre) / self.res).astype(int)
        new = np.full_like(self.last_hit, -np.inf)
        sx, sy = shift
        src_x = slice(max(sx, 0), self.n + min(sx, 0))
        dst_x = slice(max(-sx, 0), self.n + min(-sx, 0))
        src_y = slice(max(sy, 0), self.n + min(sy, 0))
        dst_y = slice(max(-sy, 0), self.n + min(-sy, 0))
        new[dst_x, dst_y] = self.last_hit[src_x, src_y]
        self.last_hit = new
        self.origin = self.origin + shift * self.res

    # ------------------------------------------------------------ update from one camera frame
    def update(self, t, pose, scan):
        """pose: (x, y, yaw) of the robot in the odometry frame; scan: obstacles.Scan."""
        x, y, yaw = pose
        self.recenter((x, y))
        c, s = np.cos(yaw), np.sin(yaw)
        # erase what the camera sees as free (cell centres in the robot frame)
        dx = self.origin[0] + self._cx - x
        dy = self.origin[1] + self._cy - y
        rx, ry = c * dx + s * dy, -s * dx + c * dy
        r = np.hypot(rx, ry)
        ang = np.arctan2(ry, rx)
        b = scan.bearings
        half = (b[-1] - b[0]) / 2 + (b[1] - b[0]) / 2 if len(b) > 1 else 0.5
        sector = np.clip(np.round((ang - b[0]) / (b[1] - b[0])).astype(int), 0, len(b) - 1)
        seen_free = (np.abs(ang) <= half) & (r > scan.min_range) & (r < scan.free_range[sector] - 1.5 * self.res)
        self.last_hit[seen_free] = -np.inf
        # stamp obstacle points
        if len(scan.points):
            px, py = scan.points[:, 0], scan.points[:, 1]
            wx, wy = x + c * px - s * py, y + s * px + c * py
            ij = self.to_cell(np.column_stack([wx, wy]))
            ij = ij[self.inside(ij)]
            if len(ij):
                cells, counts = np.unique(ij, axis=0, return_counts=True)
                cells = cells[counts >= self.min_points]
                self.last_hit[cells[:, 0], cells[:, 1]] = t

    def occupied(self, t):
        return (t - self.last_hit) < self.decay_s

    # ------------------------------------------------------------ cost map for the planner
    def _offsets(self, radius_cells):
        if radius_cells not in self._offset_cache:
            k = radius_cells
            d = [(i, j, np.hypot(i, j)) for i in range(-k, k + 1) for j in range(-k, k + 1)
                 if np.hypot(i, j) <= k]
            self._offset_cache[radius_cells] = sorted(d, key=lambda e: e[2])
        return self._offset_cache[radius_cells]

    def obstacle_distance(self, t, max_dist):
        """Distance [m] from every cell to the nearest occupied cell, capped at max_dist."""
        k = int(np.ceil(max_dist / self.res))
        occ = np.pad(self.occupied(t), k)
        dist = np.full((self.n, self.n), max_dist)
        for i, j, d in self._offsets(k):
            hit = occ[k + i:k + i + self.n, k + j:k + j + self.n]
            dist = np.where(hit & (dist > d * self.res), d * self.res, dist)
        return dist

    def cost_map(self, t, lethal_radius=0.30, soft_radius=0.60, soft_weight=8.0):
        """Per-cell cost of driving through: inf closer than lethal_radius to an obstacle
        (robot radius + safety margin), 1 + up to soft_weight in the soft band, 1 elsewhere."""
        d = self.obstacle_distance(t, soft_radius)
        band = np.clip((soft_radius - d) / (soft_radius - lethal_radius), 0.0, 1.0)
        cost = 1.0 + soft_weight * band ** 2
        cost[d < lethal_radius] = np.inf
        return cost

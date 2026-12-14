"""Person follower: state machine + map + planner + path follower + emergency stop.

    IDLE ──start() (operator raised both arms)──► FOLLOWING ◄──── person seen again ────┐
      ▲                                              │ person not seen for lost_search_s   │
      │                                              ▼                                     │
      └──── stop(), or not seen for lost_idle_s ── SEARCHING ─────────────────────────────┘
                                                    walk to where the person was last seen
                                                    (moving the way they were going), then
                                                    turn towards the side they left

Every camera frame, update() returns a walking command (vx, vy, wz) within the limits the
walking policy was trained for. The robot is holonomic: it turns towards the path (wz) and walks
along it with a forward AND a sideways part (vx, vy), so it can side-step obstacles and drift
sideways with the person without first turning on the spot. strafe=False -> vy = 0 (car-like).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .grid_map import OccupancyGrid
from .planner import plan_path

IDLE, FOLLOWING, SEARCHING = "idle", "following", "searching"


@dataclass
class FollowConfig:
    follow_dist: float = 1.2        # m, keep this far from the person (measured along the path)
    vx_max: float = 0.20            # m/s, policy training limit (forward)
    vy_max: float = 0.12            # m/s, policy training limit (sideways)
    wz_max: float = 0.6             # rad/s, policy training limit (turning)
    strafe: bool = True             # use vy (sideways walking); False = forward + turn only
    k_v: float = 0.6                # forward speed per metre of distance error
    k_w: float = 1.5                # turn rate per radian of heading error
    lookahead: float = 0.35         # m, aim at the path point this far ahead (short: no corner cutting)
    turn_in_place: float = 0.7      # rad, heading error above which the robot turns on the spot
    estop_dist: float = 0.35        # m, obstacle closer than this in front of the robot's nose -> vx = 0
    estop_half_width: float = 0.17  # m, half width of the corridor checked for the emergency stop
    side_clear: float = 0.30        # m, obstacle closer than this beside the robot -> no vy towards it
    lost_search_s: float = 1.0      # s without seeing the person -> SEARCHING
    lost_idle_s: float = 8.0        # s without seeing the person -> IDLE
    predict_s: float = 2.0          # s, how far ahead the last seen motion is extrapolated
    search_wz: float = 0.4          # rad/s, turning while looking for the person
    person_alpha: float = 0.4       # smoothing of the person position (0..1, 1 = no smoothing)
    lethal_radius: float = 0.34     # m, robot radius (~0.18) + legs swinging out + safety margin
    soft_radius: float = 0.80       # m, paths prefer to stay this far from obstacles (if there is room)
    map_size: float = 6.0           # m
    map_res: float = 0.05           # m
    map_decay_s: float = 10.0       # s
    map_min_points: int = 3         # depth points needed in one cell in one frame
    method: str = "astar"           # "astar" or "dijkstra" (same path, A* is faster)


@dataclass
class FollowDebug:
    state: str = IDLE
    path: np.ndarray | None = None          # (K, 2) world points of the planned path
    goal: np.ndarray | None = None          # world xy the planner aims for
    person: np.ndarray | None = None        # smoothed person position (world), if ever seen
    person_visible: bool = False
    distance: float | None = None           # m to the person along the path (or straight line)
    estop: bool = False
    plan_ms: float = 0.0
    cost: np.ndarray | None = field(default=None, repr=False)


class PersonFollower:
    def __init__(self, cfg: FollowConfig | None = None):
        self.cfg = cfg or FollowConfig()
        self.grid = OccupancyGrid(self.cfg.map_size, self.cfg.map_res, self.cfg.map_decay_s,
                                  self.cfg.map_min_points)
        self.state = IDLE
        self.person = None
        self.person_vel = np.zeros(2)
        self.last_seen = -math.inf
        self.last_side = 1.0
        self.debug = FollowDebug()

    # ------------------------------------------------------------ events
    def start(self, t):
        """Operator raised both arms: start following (the person must be in view)."""
        self.state = FOLLOWING
        self.last_seen = t

    def stop(self):
        self.state = IDLE

    # ------------------------------------------------------------ main update
    def update(self, t, pose, scan, person_ground=None):
        """t [s]; pose (x, y, yaw) from odometry; scan from obstacles.scan_depth;
        person_ground: (x, y) of the operator in the ground frame, or None if not seen.
        Returns (vx, vy, wz)."""
        import time
        cfg = self.cfg
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        self.grid.update(t, pose, scan)
        visible = person_ground is not None
        if visible:
            px, py = person_ground
            p = np.array([x + c * px - s * py, y + s * px + c * py])
            if self.person is None or t - self.last_seen > 1.0:
                self.person, self.person_vel = p, np.zeros(2)
            else:
                dt = max(t - self.last_seen, 1e-3)
                new = self.person + cfg.person_alpha * (p - self.person)
                self.person_vel = 0.8 * self.person_vel + 0.2 * (new - self.person) / dt
                self.person = new
            self.last_seen = t
            self.last_side = 1.0 if py >= 0 else -1.0

        lost = t - self.last_seen
        if self.state == FOLLOWING and lost > cfg.lost_search_s:
            self.state = SEARCHING
        elif self.state == SEARCHING and visible:
            self.state = FOLLOWING
        if self.state != IDLE and lost > cfg.lost_idle_s:
            self.state = IDLE

        dbg = FollowDebug(state=self.state, person=None if self.person is None else self.person.copy(),
                          person_visible=visible)
        self.debug = dbg
        if self.state == IDLE or self.person is None:
            return 0.0, 0.0, 0.0

        speed = float(np.linalg.norm(self.person_vel))
        vel = self.person_vel if speed < 0.6 else self.person_vel * (0.6 / speed)
        goal = self.person if visible else self.person + vel * min(lost, cfg.predict_s)
        dbg.goal = goal

        # a goal outside the map window: plan to where the straight line to it leaves the map
        robot_xy = np.array([x, y])
        target = goal
        half = self.grid.n * self.grid.res / 2 - 2 * self.grid.res
        centre = self.grid.origin + self.grid.n * self.grid.res / 2
        rel = goal - centre
        if np.max(np.abs(rel)) > half:
            d = goal - robot_xy
            lo, hi = 0.0, 1.0                                   # largest fraction of d inside the window
            for _ in range(20):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.max(np.abs(robot_xy + mid * d - centre)) <= half else (lo, mid)
            target = robot_xy + lo * d

        t0 = time.perf_counter()
        cost = self.grid.cost_map(t, cfg.lethal_radius, cfg.soft_radius)
        cells, _ = plan_path(cost, tuple(self.grid.to_cell((x, y))), tuple(self.grid.to_cell(target)), cfg.method)
        dbg.plan_ms = (time.perf_counter() - t0) * 1000
        dbg.cost = cost
        path = None if cells is None else self.grid.to_world(np.array(cells))
        if path is not None:
            path[0] = robot_xy
            if np.isfinite(cost[tuple(self.grid.to_cell(target))]):
                path[-1] = target
            if target is not goal:
                path = np.vstack([path, goal])                  # beyond the map: straight on
        dbg.path = path

        to_goal = goal - robot_xy
        straight = float(np.linalg.norm(to_goal))
        length = straight if path is None else float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        dbg.distance = length

        def heading_error(target):
            d = target - np.array([x, y])
            a = math.atan2(d[1], d[0]) - yaw
            return (a + math.pi) % (2 * math.pi) - math.pi

        if self.state == FOLLOWING:
            if path is None or length <= cfg.follow_dist:
                vx, vy, wz = 0.0, 0.0, self._turn(heading_error(goal), deadband=0.12)   # wait, face the person
            else:
                vx, vy, wz = self._pursue(path, x, y, heading_error, length - cfg.follow_dist)
        else:                                                                   # SEARCHING
            if path is not None and straight > 0.5:
                vx, vy, wz = self._pursue(path, x, y, heading_error, straight)
            else:
                vx, vy, wz = 0.0, 0.0, self.last_side * cfg.search_wz

        if vx > 0 and self._blocked_ahead(scan):
            vx, dbg.estop = 0.0, True
        if vy != 0 and self._blocked_side(scan, np.sign(vy)):
            vy, dbg.estop = 0.0, True
        return float(vx), float(vy), float(wz)

    # ------------------------------------------------------------ helpers
    def _turn(self, err, deadband=0.0):
        if abs(err) < deadband:
            return 0.0
        return float(np.clip(self.cfg.k_w * err, -self.cfg.wz_max, self.cfg.wz_max))

    def _pursue(self, path, x, y, heading_error, dist_error):
        """Pure pursuit: aim at the first path point at least `lookahead` away."""
        cfg = self.cfg
        d = np.linalg.norm(path - np.array([x, y]), axis=1)
        ahead = np.nonzero(d >= cfg.lookahead)[0]
        target = path[ahead[0]] if len(ahead) else path[-1]
        err = heading_error(target)
        wz = self._turn(err)
        speed = float(np.clip(cfg.k_v * dist_error, 0.0, cfg.vx_max))
        if not cfg.strafe:
            return (0.0 if abs(err) > cfg.turn_in_place else speed * math.cos(err)), 0.0, wz
        # walk straight at the path point: forward part + sideways part (in the body frame)
        vx = max(speed * math.cos(err), 0.0) if abs(err) <= cfg.turn_in_place else 0.0
        vy = float(np.clip(speed * math.sin(err), -cfg.vy_max, cfg.vy_max))
        return vx, vy, wz

    def _blocked_side(self, scan, side):
        p = scan.points
        if not len(p):
            return False
        return bool(np.any((p[:, 0] > -0.25) & (p[:, 0] < 0.35) & (side * p[:, 1] > 0)
                           & (np.abs(p[:, 1]) < self.cfg.side_clear + 0.10)))

    def _blocked_ahead(self, scan):
        p = scan.points
        if not len(p):
            return False
        cfg = self.cfg
        return bool(np.any((p[:, 0] > 0) & (p[:, 0] < cfg.estop_dist + 0.15) & (np.abs(p[:, 1]) < cfg.estop_half_width)))

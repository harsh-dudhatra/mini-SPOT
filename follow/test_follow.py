"""Tests for the person-following code, on synthetic depth images (no simulator needed).

    python -m pytest follow -q
"""
import math

import numpy as np

from follow import (CameraModel, FollowConfig, OccupancyGrid, PersonFollower, level_rotation,
                    person_position, plan_path, scan_depth)
from follow.follower import FOLLOWING, IDLE, SEARCHING

CAM = CameraModel.from_fov(212, 120, 58.0, pos_body=(0.15, 0.0, 0.03), tilt_down_deg=10.0)
H = 0.22                          # trunk height above the floor
LEVEL = np.eye(3)


def render_depth(boxes=(), cam=CAM, trunk_height=H):
    """Ray-cast a flat floor + axis-aligned boxes (x0, x1, y0, y1, height) seen from the robot."""
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    rays_opt = np.column_stack([(u.ravel() - cam.cx) / cam.fx, (v.ravel() - cam.cy) / cam.fy,
                                np.ones(u.size)])                           # z = 1
    origin = cam.optical_to_ground(np.zeros((1, 3)), LEVEL, trunk_height)[0]
    dirs = cam.optical_to_ground(rays_opt, LEVEL, trunk_height) - origin    # per unit depth
    t = np.full(len(dirs), np.inf)
    down = dirs[:, 2] < -1e-9
    t[down] = origin[2] / -dirs[down, 2]                                    # floor
    for x0, x1, y0, y1, hgt in boxes:
        for px in (x0, x1):                                                 # faces x = const
            tt = (px - origin[0]) / np.where(np.abs(dirs[:, 0]) > 1e-9, dirs[:, 0], np.nan)
            hit = origin + tt[:, None] * dirs
            ok = (tt > 0) & (hit[:, 1] >= y0) & (hit[:, 1] <= y1) & (hit[:, 2] >= 0) & (hit[:, 2] <= hgt)
            t[ok] = np.minimum(t[ok], tt[ok])
        for py in (y0, y1):                                                 # faces y = const
            tt = (py - origin[1]) / np.where(np.abs(dirs[:, 1]) > 1e-9, dirs[:, 1], np.nan)
            hit = origin + tt[:, None] * dirs
            ok = (tt > 0) & (hit[:, 0] >= x0) & (hit[:, 0] <= x1) & (hit[:, 2] >= 0) & (hit[:, 2] <= hgt)
            t[ok] = np.minimum(t[ok], tt[ok])
    t[~np.isfinite(t) | (t > 10)] = 0.0                                     # no return
    return t.reshape(cam.height, cam.width)


# ---------------------------------------------------------------- camera
def test_level_rotation():
    assert np.allclose(level_rotation([0, 0, -1]), np.eye(3))
    tilt = np.radians(20)
    g = np.array([np.sin(tilt), 0, -np.cos(tilt)])          # nose up 20 deg: gravity leans back
    assert np.allclose(level_rotation(g) @ g, [0, 0, -1])


def test_centre_pixel_lands_on_the_floor_ahead():
    d = render_depth()
    p = CAM.optical_to_ground(CAM.pixels_to_optical(np.array([CAM.cx]), np.array([CAM.cy]),
                                                    np.array([d[60, 106]])), LEVEL, H)[0]
    assert abs(p[2]) < 0.01 and p[0] > 1.0 and abs(p[1]) < 0.01


# ---------------------------------------------------------------- obstacles
def test_floor_is_not_an_obstacle():
    scan = scan_depth(render_depth(), CAM, LEVEL, H, stride=2)
    assert len(scan.points) == 0
    assert scan.free_range.min() > 1.0
    assert 0.2 < scan.min_range < 0.8


def test_box_ahead_is_found_and_blocks_free_space():
    scan = scan_depth(render_depth([(1.5, 1.8, -0.3, 0.3, 0.5)]), CAM, LEVEL, H, stride=2)
    assert len(scan.points) > 20
    assert np.all(np.abs(scan.points[:, 0] - 1.5) < 0.1)
    assert np.all(np.abs(scan.points[:, 1]) < 0.35)
    centre = np.abs(scan.bearings) < 0.1
    assert np.all(scan.free_range[centre] < 1.6)


def test_person_is_not_an_obstacle():
    depth = render_depth([(1.5, 1.7, -0.2, 0.2, 1.7)])
    mask = (depth > 0) & (np.abs(depth - 1.5) < 0.3)
    scan = scan_depth(depth, CAM, LEVEL, H, person_mask=mask, stride=2)
    assert len(scan.points) == 0
    pos, dist = person_position(depth, CAM, LEVEL, H, mask=mask)
    assert abs(pos[0] - 1.5) < 0.15 and abs(pos[1]) < 0.1


# ---------------------------------------------------------------- map
def test_grid_remembers_then_forgets():
    g = OccupancyGrid(size_m=6, res=0.05, decay_s=2.0)
    scan = scan_depth(render_depth([(1.5, 1.8, -0.3, 0.3, 0.5)]), CAM, LEVEL, H, stride=2)
    g.update(0.0, (0, 0, 0), scan)
    assert g.occupied(0.5)[g.to_cell((1.5, 0.0))[0], g.to_cell((1.5, 0.0))[1]]
    assert not g.occupied(3.0).any()                        # faded after decay_s


def test_grid_erases_what_it_sees_free():
    g = OccupancyGrid(size_m=6, res=0.05, decay_s=100)
    g.update(0.0, (0, 0, 0), scan_depth(render_depth([(1.5, 1.8, -0.3, 0.3, 0.5)]), CAM, LEVEL, H, stride=2))
    g.update(1.0, (0, 0, 0), scan_depth(render_depth(), CAM, LEVEL, H, stride=2))   # box gone
    i, j = g.to_cell((1.5, 0.0))
    assert not g.occupied(1.0)[i, j]


def test_grid_recentres_and_keeps_obstacles():
    g = OccupancyGrid(size_m=6, res=0.05, decay_s=100)
    g.update(0.0, (0, 0, 0), scan_depth(render_depth([(1.5, 1.8, -0.3, 0.3, 0.5)]), CAM, LEVEL, H, stride=2))
    g.recenter((2.5, 0.0))
    i, j = g.to_cell((1.5, 0.0))
    assert g.occupied(1.0)[i, j]


# ---------------------------------------------------------------- planner
def _wall_with_gap():
    cost = np.ones((60, 60))
    cost[30, :] = np.inf
    cost[30, 40:44] = 1.0                                   # gap
    return cost


def test_path_goes_through_the_gap():
    path, _ = plan_path(_wall_with_gap(), (10, 10), (50, 10))
    assert path[0] == (10, 10) and path[-1] == (50, 10)
    crossing = [c for c in path if c[0] == 30]
    assert crossing and all(40 <= c[1] < 44 for c in crossing)


def test_dijkstra_and_astar_find_equally_short_paths():
    _, c1 = plan_path(_wall_with_gap(), (10, 10), (50, 10), method="dijkstra")
    _, c2 = plan_path(_wall_with_gap(), (10, 10), (50, 10), method="astar")
    assert math.isclose(c1, c2, rel_tol=1e-9)


def test_no_path_through_a_closed_wall():
    cost = _wall_with_gap()
    cost[30, :] = np.inf
    path, c = plan_path(cost, (10, 10), (50, 10))
    assert path is None and c == math.inf


def test_blocked_goal_uses_nearest_free_cell():
    cost = np.ones((40, 40))
    cost[20:25, 20:25] = np.inf
    path, _ = plan_path(cost, (5, 5), (22, 22))
    assert path is not None and np.isfinite(cost[path[-1]])


# ---------------------------------------------------------------- follower
def _follow(person, boxes=(), t=0.0, f=None):
    f = f or PersonFollower()
    if f.state == IDLE:
        f.start(t)
    scan = scan_depth(render_depth(boxes), CAM, LEVEL, H, stride=2)
    return f, f.update(t, (0.0, 0.0, 0.0), scan, person)


def test_walks_towards_a_far_person_and_waits_near_one():
    _, (vx, _, wz) = _follow((3.0, 0.0))
    assert vx > 0.1 and abs(wz) < 0.1
    _, (vx, _, _) = _follow((1.0, 0.0))
    assert vx == 0.0


def test_turns_towards_the_person():
    _, (_, _, wz) = _follow((2.0, 1.5))
    assert wz > 0.3
    _, (_, _, wz) = _follow((2.0, -1.5))
    assert wz < -0.3


def test_stays_within_training_limits():
    _, (vx, vy, wz) = _follow((5.0, 0.0))
    assert 0 <= vx <= 0.2 and abs(vy) <= 0.12 and abs(wz) <= 0.6


def test_emergency_stop_when_something_is_right_in_front():
    _, (vx, _, _) = _follow((3.0, 0.0), boxes=[(0.4, 0.6, -0.4, 0.4, 0.4)])
    assert vx == 0.0


def test_lost_person_search_then_idle():
    f, _ = _follow((2.5, 0.5))
    scan = scan_depth(render_depth(), CAM, LEVEL, H, stride=2)
    f.update(0.5, (0, 0, 0), scan, None)
    assert f.state == FOLLOWING
    f.update(2.0, (0, 0, 0), scan, None)
    assert f.state == SEARCHING
    f.update(5.0, (0, 0, 0), scan, (2.0, 0.0))
    assert f.state == FOLLOWING
    f.update(20.0, (0, 0, 0), scan, None)
    assert f.state == IDLE
    assert f.update(20.1, (0, 0, 0), scan, None) == (0.0, 0.0, 0.0)


def test_goes_around_a_box_between_robot_and_person():
    f, _ = _follow((3.5, 0.0), boxes=[(1.4, 1.8, -0.3, 0.3, 0.5)])
    path = f.debug.path
    assert path is not None
    near_box = path[(path[:, 0] > 1.2) & (path[:, 0] < 2.0)]
    assert len(near_box) and np.all(np.abs(near_box[:, 1]) > 0.3 + 0.25)   # box half width + clearance


def test_strafes_towards_person_on_the_side():
    _, (vx, vy, wz) = _follow((2.5, 1.2))                   # person ahead and to the left
    assert vy > 0.02 and wz > 0 and vx >= 0


def test_no_strafe_when_disabled():
    from follow import FollowConfig
    _, (_, vy, _) = _follow((2.5, 1.2), f=PersonFollower(FollowConfig(strafe=False)))
    assert vy == 0.0

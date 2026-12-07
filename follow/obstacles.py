"""Depth image -> what is around the robot (one camera frame).

  scan_depth()       obstacle points (floor and the followed person removed) + how far the camera
                     can see free space in each direction (used to erase old obstacles)
  person_position()  the followed person's position on the floor, from their box or pixel mask
"""
from dataclasses import dataclass

import numpy as np

from .camera import CameraModel


@dataclass
class Scan:
    points: np.ndarray        # (N, 2) obstacle points x, y in the ground frame [m]
    bearings: np.ndarray      # (B,) direction of each free-space sector [rad], 0 = straight ahead, + = left
    free_range: np.ndarray    # (B,) free space is known up to this distance in that sector [m]
    min_range: float          # closer than this the camera cannot see the floor (blind zone)


def _ground_points(depth, cam, R_level, trunk_height, stride, max_range, keep=None):
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[v, u]
    ok = (z > 0.1) & (z < max_range + 1.0) & np.isfinite(z)
    if keep is not None:
        ok &= keep[v, u]
    p = cam.optical_to_ground(cam.pixels_to_optical(u[ok], v[ok], z[ok]), R_level, trunk_height)
    return p, u[ok], v[ok]


def scan_depth(depth, cam: CameraModel, R_level, trunk_height, person_mask=None, stride=4,
               min_height=0.05, max_height=0.6, max_range=4.0, n_sectors=48, self_box=(0.30, 0.16)):
    """One depth frame -> Scan.

    Floor removal: every point gets its height above the floor (camera pose + IMU tilt);
    below `min_height` it is floor, above `max_height` the robot fits underneath.
    person_mask: HxW bool of the followed person (not an obstacle, but they do block the view).
    self_box: (x, half width) [m] around the robot's own nose: points in there are the robot's own
              front legs swinging into view, not obstacles.
    """
    p, u, v = _ground_points(depth, cam, R_level, trunk_height, stride, max_range)
    if person_mask is not None:
        is_person = person_mask[v, u]
    else:
        is_person = np.zeros(len(p), bool)
    h = p[:, 2]
    rng = np.hypot(p[:, 0], p[:, 1])
    own_legs = (p[:, 0] < self_box[0]) & (np.abs(p[:, 1]) < self_box[1])
    obstacle = (h > min_height) & (h < max_height) & (rng < max_range) & ~is_person & ~own_legs
    blocks_view = (h > min_height) & (rng < max_range) & ~own_legs    # obstacles and the person

    half = cam.hfov / 2
    bearings = np.linspace(-half, half, n_sectors)
    edges = np.linspace(-half, half, n_sectors + 1)
    ang = np.arctan2(p[:, 1], p[:, 0])
    sector = np.clip(np.digitize(ang, edges) - 1, 0, n_sectors - 1)
    free = np.full(n_sectors, max_range)
    # floor seen up to distance d in a sector -> free up to d (beyond the floor we know nothing)
    floor = h <= min_height
    floor_far = np.zeros(n_sectors)
    np.maximum.at(floor_far, sector[floor], rng[floor])
    free = np.minimum(free, np.maximum(floor_far, 0.0))
    np.minimum.at(free, sector[blocks_view], rng[blocks_view])

    # blind zone: where the lowest image row meets the floor
    cam_g = cam.optical_to_ground(np.zeros((1, 3)), R_level, trunk_height)[0]
    low = cam.optical_to_ground(cam.pixels_to_optical(np.array([cam.cx]), np.array([cam.height - 1.0]),
                                                      np.array([1.0])), R_level, trunk_height)[0]
    ray = low - cam_g                                   # lowest viewing ray, followed to the floor
    hit = cam_g + ray * (cam_g[2] / -ray[2]) if ray[2] < -1e-6 else cam_g + ray
    return Scan(p[obstacle, :2], bearings, free, float(np.hypot(hit[0], hit[1])))


def person_position(depth, cam: CameraModel, R_level, trunk_height, box=None, mask=None, shrink=0.3):
    """Followed person's floor position (x, y) in the ground frame, and their distance [m].

    box: (x1, y1, x2, y2) from the detector (the middle of the box is used, edges often hit the
         background); or mask: HxW bool (simulation). Returns None if there is no valid depth.
    """
    if mask is not None:
        v, u = np.nonzero(mask)
    elif box is not None:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        xa, xb = int(x1 + shrink * w), int(max(x2 - shrink * w, x1 + shrink * w + 1))
        ya, yb = int(y1 + shrink * h), int(max(y2 - shrink * h, y1 + shrink * h + 1))
        v, u = np.mgrid[max(ya, 0):min(yb, depth.shape[0]), max(xa, 0):min(xb, depth.shape[1])]
        v, u = v.ravel(), u.ravel()
    else:
        return None
    z = depth[v, u]
    ok = (z > 0.1) & np.isfinite(z)
    if ok.sum() < 10:
        return None
    zm = float(np.median(z[ok]))
    p = cam.optical_to_ground(cam.pixels_to_optical(np.array([np.median(u[ok])]), np.array([np.median(v[ok])]),
                                                    np.array([zm])), R_level, trunk_height)[0]
    return np.array([p[0], p[1]]), float(np.hypot(p[0], p[1]))

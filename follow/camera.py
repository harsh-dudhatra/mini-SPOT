"""Camera model: pixel + depth -> 3D point in the robot's level ground frame.

Frames
  optical   x right, y down, z forward (RealSense / OpenCV convention; depth = z)
  body      robot trunk: x forward, y left, z up (MuJoCo convention)
  ground    below the trunk on the floor, x forward / y left like the body, but LEVEL
            (roll and pitch removed with the IMU), z up = height above the floor
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pos_body: np.ndarray          # camera position in the body frame [m]
    R_body_opt: np.ndarray        # rotation optical -> body

    @classmethod
    def from_fov(cls, width, height, vfov_deg, pos_body=(0.15, 0.0, 0.03), tilt_down_deg=10.0):
        """Square pixels, principal point in the image centre, camera looking forward and
        tilted down by `tilt_down_deg` (like a D435i on the robot's nose)."""
        f = (height / 2) / np.tan(np.radians(vfov_deg) / 2)
        t = np.radians(tilt_down_deg)
        right = np.array([0.0, -1.0, 0.0])
        down = np.array([-np.sin(t), 0.0, -np.cos(t)])
        forward = np.array([np.cos(t), 0.0, -np.sin(t)])
        R = np.column_stack([right, down, forward])
        return cls(width, height, f, f, (width - 1) / 2, (height - 1) / 2,
                   np.asarray(pos_body, float), R)

    @property
    def hfov(self):
        return 2 * np.arctan((self.width / 2) / self.fx)

    def pixels_to_optical(self, u, v, z):
        """Arrays of pixel columns u, rows v and depths z -> (N, 3) points in the optical frame."""
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        return np.column_stack([x, y, z])

    def optical_to_ground(self, p_opt, R_level, trunk_height):
        """(N, 3) optical points -> ground frame. R_level: body -> level (from level_rotation)."""
        p_body = p_opt @ self.R_body_opt.T + self.pos_body
        p = p_body @ R_level.T
        p[:, 2] += trunk_height
        return p


def level_rotation(gravity_body):
    """Rotation body -> level frame (same heading, roll and pitch removed).

    gravity_body: direction of gravity measured in the body frame (IMU), e.g. (0, 0, -1) when level.
    Returns the smallest rotation that turns it into (0, 0, -1).
    """
    g = np.asarray(gravity_body, float)
    g = g / np.linalg.norm(g)
    target = np.array([0.0, 0.0, -1.0])
    v = np.cross(g, target)
    c = float(np.dot(g, target))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)

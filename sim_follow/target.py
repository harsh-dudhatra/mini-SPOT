"""The walking person: follows waypoints at a set speed, raises both arms to start the robot,
can stop for a while or vanish (walks out of the building)."""
from dataclasses import dataclass

import numpy as np

SHOULDER = np.array([0.0, 0.24, 1.45])          # left shoulder in the person frame (x forward)


def _quat_z(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


@dataclass
class WalkingPerson:
    waypoints: list                   # [(x, y), ...] or [(x, y, pause_s), ...]
    speed: float = 0.15               # m/s
    arms_up: tuple = (1.0, 2.5)       # s: both arms up during this time (the start gesture)
    start_walk: float = 4.0           # s
    vanish_at: float | None = None    # s: the person leaves (moved far away)

    def __post_init__(self):
        pts = [np.array(w[:2], float) for w in self.waypoints]
        pauses = [w[2] if len(w) > 2 else 0.0 for w in self.waypoints]
        # timeline: (t_start, t_end, p_from, p_to)
        self.segments, t = [], self.start_walk
        for a, b, pause in zip(pts[:-1], pts[1:], pauses[1:]):
            dur = np.linalg.norm(b - a) / self.speed
            self.segments.append((t, t + dur, a, b))
            t += dur
            if pause:
                self.segments.append((t, t + pause, b, b))
                t += pause
        self.end_time = t
        self._yaw = float(np.arctan2(*(pts[1] - pts[0])[::-1])) if len(pts) > 1 else 0.0
        self.start = pts[0]

    def state(self, t):
        """(x, y), yaw, arms_up, present"""
        if self.vanish_at is not None and t >= self.vanish_at:
            return np.array([60.0, 60.0]), 0.0, False, False
        p = self.start
        for t0, t1, a, b in self.segments:
            if t < t0:
                break
            moving = np.linalg.norm(b - a) > 1e-6
            if moving:
                self._yaw = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
            if t < t1:
                p = a + (t - t0) / (t1 - t0) * (b - a)
                break
            p = b
        up = self.arms_up[0] <= t < self.arms_up[1]
        return p, self._yaw, up, True

    def apply(self, model, data, t):
        """Move the person's mocap bodies."""
        p, yaw, up, _ = self.state(t)
        bid = lambda n: model.body_mocapid[model.body(n).id]
        data.mocap_pos[bid("person")] = [p[0], p[1], 0.0]
        data.mocap_quat[bid("person")] = _quat_z(yaw)
        c, s = np.cos(yaw), np.sin(yaw)
        for name, side in (("person_larm", 1.0), ("person_rarm", -1.0)):
            sh = SHOULDER * [1, side, 1]
            data.mocap_pos[bid(name)] = [p[0] + c * sh[0] - s * sh[1], p[1] + s * sh[0] + c * sh[1], sh[2]]
            # arm hangs down (capsule along -z); up = swung 160 deg sideways over the head
            roll = side * np.radians(160 if up else 8)
            q_roll = np.array([np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0])
            data.mocap_quat[bid(name)] = _quat_mul(_quat_z(yaw), q_roll)

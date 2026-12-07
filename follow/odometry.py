"""Dead reckoning: integrate body-frame velocities into a pose (x, y, yaw) in the odometry frame.

On the robot the inputs are the commanded/estimated forward and sideways speed and the IMU's
yaw rate; in the simulation they are the true velocities plus scale error and gyro drift, so the
map has to cope with the same kind of errors as on the robot.
"""
import numpy as np


class Odometry:
    def __init__(self, scale=1.0, gyro_bias=0.0, noise=0.0, seed=None):
        self.scale = scale              # e.g. 1.08 = thinks it walked 8 % further than it did
        self.gyro_bias = gyro_bias      # rad/s added to the yaw rate (heading drifts)
        self.noise = noise              # std of random velocity noise [m/s, rad/s]
        self.rng = np.random.default_rng(seed)
        self.pose = np.zeros(3)

    def update(self, dt, vx, vy, wz):
        if self.noise:
            vx, vy, wz = np.array([vx, vy, wz]) + self.rng.normal(0, self.noise, 3)
        vx, vy = vx * self.scale, vy * self.scale
        wz = wz + self.gyro_bias
        x, y, yaw = self.pose
        mid = yaw + 0.5 * wz * dt
        self.pose = np.array([x + (np.cos(mid) * vx - np.sin(mid) * vy) * dt,
                              y + (np.sin(mid) * vx + np.cos(mid) * vy) * dt,
                              (yaw + wz * dt + np.pi) % (2 * np.pi) - np.pi])
        return self.pose

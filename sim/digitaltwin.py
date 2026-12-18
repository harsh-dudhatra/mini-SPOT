"""Digital twin of Mini-SPOT: the MuJoCo model floating in empty space (no ground, no gravity).

    12 servo commands [rad]  --MujocoDriver.to_ctrl-->  MuJoCo position servos  -> legs move
    6 IMU values             --ImuOrientation------->  roll, pitch, yaw         -> trunk orientation

IMU values are SerialParser's format: [gx, gy, gz, wx, wy, wz]
    gx, gy, gz  gravity vector (m/s^2, BNO055 axes)  -> roll, pitch   (absolute, no drift)
    wx, wy, wz  gyro (rad/s, BNO055 axes)             -> yaw           (integrated, drifts slowly)
Gravity carries no heading, so yaw can only come from the gyro. The IMU mounting (IMU_TO_BODY,
GRAVITY_SIGN) is taken from sim/rl_deploy_serial.py, so the twin and the deploy code agree.

Joint angles are the MuJoCo ones (shoulder, thigh, calf per leg, FR FL RR RL), the same 12 numbers
rl_deploy_serial.py sends to SerialParser.send_angles; SerialParser.SIM_HOME is the stand pose.

The trunk is pinned in place every step (position fixed, orientation = IMU), so leg motion cannot
push it around; the legs still go through the position servos, so they move like the real ones.

    python -m sim.digitaltwin              # demo: legs wave, body rolls / pitches / turns
    python -m sim.digitaltwin --serial     # IMU from the real robot (read only, legs at home pose)
    python -m sim.digitaltwin --serial --port /dev/ttyUSB0

From other code:
    twin = DigitalTwin()
    twin.update(joint_angles_12, imu_6, dt)     # call at your loop rate, then twin.sync()
"""
import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from sim import SerialParser as sp
from sim.bezier3d import LEG_NAMES
from sim.mujoco_driver import MujocoDriver
from sim.rl_deploy_serial import GRAVITY_SIGN, IMU_TO_BODY, imu_to_body

MODEL_XML = Path(__file__).resolve().parent.parent / "assets" / "scene_twin.xml"   # robot + sky, no floor
TRUNK_POS = np.array([0.0, 0.0, 0.40])     # where the twin floats (m)
RATE_HZ = sp.RATE_HZ                       # 50 Hz, same as the robot loop


# ================================================================
#  IMU -> roll, pitch, yaw
# ================================================================
class ImuOrientation:
    """6 IMU values -> (roll, pitch, yaw) in rad, body frame x forward, y left, z up (ZYX Euler).

    Unit gravity in the body frame for ZYX Euler angles is (sin p, -sin r cos p, -cos r cos p), so
        roll  = atan2(-gy, -gz)        pitch = atan2(gx, hypot(gy, gz))
    yaw rate from the body rates: yaw_dot = (wy sin r + wz cos r) / cos p, integrated over dt."""

    def __init__(self):
        self.roll = self.pitch = self.yaw = 0.0
        self.status = "no IMU data yet"     # why the trunk is (not) rotating, printed on change

    def update(self, imu, dt):
        body = imu_to_body(imu)            # (unit gravity, gyro) in body axes, None if not ready
        if body is None:
            self.status = (f"IMU gravity vector is zero {list(imu[:3])} - BNO055 not in fusion "
                           "mode / not calibrated? trunk stays put")
            return self.rpy
        self.status = "IMU ok, trunk follows it"
        g, w = body
        self.roll = math.atan2(-g[1], -g[2])
        self.pitch = math.atan2(g[0], math.hypot(g[1], g[2]))
        cos_p = math.cos(self.pitch)
        if abs(cos_p) > 1e-3:              # yaw is undefined pointing straight up / down
            yaw_rate = (w[1] * math.sin(self.roll) + w[2] * math.cos(self.roll)) / cos_p
            self.yaw = (self.yaw + yaw_rate * dt + math.pi) % (2 * math.pi) - math.pi
        return self.rpy

    def reset_yaw(self):
        self.yaw = 0.0

    @property
    def rpy(self):
        return self.roll, self.pitch, self.yaw


def rpy_to_quat(roll, pitch, yaw):
    """ZYX Euler -> MuJoCo quaternion (w, x, y, z), R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp_ = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp_ * sy,
                     sr * cp * cy - cr * sp_ * sy,
                     cr * sp_ * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp_ * cy])


# ================================================================
#  the twin
# ================================================================
class DigitalTwin:
    def __init__(self, viewer=True):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
        self.model.opt.gravity[:] = 0.0
        self.data = mujoco.MjData(self.model)
        self.driver = MujocoDriver(self.model, LEG_NAMES)
        self.orientation = ImuOrientation()
        self.q_cmd = np.array(sp.SIM_HOME, dtype=float)
        self.last_status = None

        # start the legs in the home pose (qpos0 = 0 is outside the knee range)
        for ids, q in zip(self.driver.act, self.q_cmd.reshape(4, 3)):
            for a, angle in zip(ids, q):
                joint = self.model.actuator_trnid[a, 0]
                self.data.qpos[self.model.jnt_qposadr[joint]] = angle
        self._pin_trunk()
        mujoco.mj_forward(self.model, self.data)

        self.viewer = None
        if viewer:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def _pin_trunk(self):
        self.data.qpos[0:3] = TRUNK_POS
        self.data.qpos[3:7] = rpy_to_quat(*self.orientation.rpy)
        self.data.qvel[0:6] = 0.0

    def update(self, joint_angles=None, imu=None, dt=1.0 / RATE_HZ):
        """joint_angles: 12 MuJoCo angles [rad] (None = keep the last command).
        imu: [gx, gy, gz, wx, wy, wz] as SerialParser gives it (None = keep the last orientation).
        Advances the simulation by dt."""
        if joint_angles is not None:
            self.q_cmd = np.asarray(joint_angles, dtype=float).reshape(12)
        if imu is not None:
            self.orientation.update(imu, dt)
        if self.orientation.status != self.last_status:
            self.last_status = self.orientation.status
            print(f"\n>> twin: {self.last_status}")
        self.data.ctrl[:] = self.driver.to_ctrl(self.q_cmd.reshape(4, 3))
        for _ in range(max(1, round(dt / self.model.opt.timestep))):
            self._pin_trunk()
            mujoco.mj_step(self.model, self.data)
        self._pin_trunk()
        mujoco.mj_forward(self.model, self.data)
        return self.orientation.rpy

    def sync(self):
        """Redraw the viewer; False once the window is closed."""
        if self.viewer is None:
            return True
        if not self.viewer.is_running():
            return False
        self.viewer.sync()
        return True

    def close(self):
        if self.viewer is not None:
            self.viewer.close()


# ================================================================
#  sources
# ================================================================
def demo_inputs(t):
    """Fake robot: legs wave around the home pose, body rolls / pitches / turns.
    Builds the IMU values the BNO055 would send, so the full IMU path is exercised."""
    q = np.array(sp.SIM_HOME, dtype=float)
    for leg in range(4):
        s = math.sin(2 * math.pi * 0.5 * t + leg * math.pi / 2)
        q[3 * leg + 1] += 0.3 * s                  # thigh
        q[3 * leg + 2] -= 0.3 * (1 + s) / 2         # calf

    f = 2 * math.pi * 0.2
    r, r_dot = 0.3 * math.sin(f * t), 0.3 * f * math.cos(f * t)
    p, p_dot = 0.2 * math.sin(f * t * 0.7), 0.2 * f * 0.7 * math.cos(f * t * 0.7)
    y_dot = 0.5
    down = np.array([math.sin(p), -math.sin(r) * math.cos(p), -math.cos(r) * math.cos(p)])
    w = np.array([r_dot - y_dot * math.sin(p),
                  p_dot * math.cos(r) + y_dot * math.cos(p) * math.sin(r),
                  -p_dot * math.sin(r) + y_dot * math.cos(p) * math.cos(r)])
    grav_raw = IMU_TO_BODY.T @ (9.81 * down / GRAVITY_SIGN)
    gyro_raw = IMU_TO_BODY.T @ w
    return q, [*grav_raw, *gyro_raw]


def run(twin, source):
    """source(t) -> (joint_angles or None, imu or None), called at RATE_HZ."""
    dt = 1.0 / RATE_HZ
    t0 = clock = time.perf_counter()
    n = 0
    try:
        while True:
            q, imu = source(time.perf_counter() - t0)
            roll, pitch, yaw = twin.update(q, imu, dt)
            if not twin.sync():
                break
            if n % (RATE_HZ // 5) == 0:
                print(f"\rroll {math.degrees(roll):+7.1f}  pitch {math.degrees(pitch):+7.1f}  "
                      f"yaw {math.degrees(yaw):+7.1f} deg", end="", flush=True)
            n += 1
            clock += dt
            sleep = clock - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                clock = time.perf_counter()      # fell behind: no catch-up burst
    except KeyboardInterrupt:
        pass
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--serial", action="store_true", help="IMU from the real robot (read only)")
    ap.add_argument("--port", default=sp.PORT)
    ap.add_argument("--baud", type=int, default=sp.BAUD)
    args = ap.parse_args()

    twin = DigitalTwin()
    try:
        if args.serial:
            from sim.rl_deploy_serial import SerialLink
            sp.PORT, sp.BAUD = args.port, args.baud
            ser = SerialLink.open_port()          # boot drain with a time limit
            print("reading IMU only, nothing is sent to the robot; Ctrl+C or close the window to quit")
            try:
                run(twin, lambda t: (None, sp.read_imu(ser)))
            finally:
                ser.close()
        else:
            run(twin, demo_inputs)
    finally:
        twin.close()


if __name__ == "__main__":
    main()

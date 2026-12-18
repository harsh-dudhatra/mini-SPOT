"""Run the trained gait policy (or the plain Bezier gait) on the real Mini-SPOT over serial.

    Jetson (this script)  <--- USB serial --->  ESP32  --> PCA9685 --> 12 servos
                                                       <-- BNO055 IMU (optional)

Every 20 ms (50 Hz, same as training):
    IMU (or a fake level IMU) --> policy --> 12 MuJoCo joint angles [rad]
        --> SerialParser.sim_to_angles / rad_to_pulse --> 12 pulses [us] --> ESP32

All MuJoCo -> real robot conversion (home offsets, signs, us/rad, clamping) and the serial
protocol live in sim/SerialParser.py; this file only runs the policy and the safety logic.

    python -m sim.rl_deploy_serial                    # trained network, port from SerialParser.PORT
    python -m sim.rl_deploy_serial --port /dev/ttyUSB0
    python -m sim.rl_deploy_serial --plain            # plain paper gait, no network
    python -m sim.rl_deploy_serial --no-imu           # ignore the IMU even if one is connected
    python -m sim.rl_deploy_serial --dry-run          # no ESP32: prints the pulses once a second
    python -m sim.rl_deploy_serial --dtwin            # also show the robot in the MuJoCo digital twin

--dtwin: sim/digitaltwin.py mirrors the robot live: legs = the angles sent to the servos,
trunk orientation = the ESP32's IMU (level without one). Closing the window stops the robot like Ctrl+C.

No IMU: if no "I,..." line arrives within IMU_DETECT_S after boot (or with --no-imu), the policy
gets a level, still body and the tilt / IMU-timeout safety stops are OFF -> keep it on a stand.

Drive (type + Enter, or --gamepad): w forward  s backward  a strafe left  d strafe right
                                    q turn left  e turn right  x stop     Ctrl+C = stand, then quit
"""
import argparse
import time

import numpy as np
import serial

from sim import SerialParser as sp
from sim.gamepad import QuitRequested, open_gamepad
from sim.bezier3d import GAITS
from sim.rl_command import MODEL_PATH
from sim.rl_deploy import GaitPolicy, read_keyboard

# ================================================================
#  settings
# ================================================================
STAND_S = 2.0                # hold the stand pose this long before the gait starts
MAX_JOINT_SPEED = 6.0   # rad/s, per-joint rate limit on the commanded angles
SHUTDOWN_HOLD_S = 0.5        # hold the stand pose this long when stopping

BOOT_WAIT_S = 2.0            # opening the port resets the ESP32
BOOT_DRAIN_S = 1.0           # max time spent printing boot output
IMU_DETECT_S = 1.0           # no IMU line within this time after boot -> run without IMU
IMU_TIMEOUT_S = 0.2          # IMU was found but went silent this long -> stand and quit
TILT_STOP = -0.5             # gravity z above this (tilted > 60 deg) -> stop

# IMU -> body frame (x forward, y left, z up, like the simulation).
# Check: level -> gravity ~ (0, 0, -1); nose down -> x > 0; left side down -> y > 0; turn left -> gyro z > 0.
IMU_TO_BODY = np.eye(3)      # rotation from the BNO055 axes to the body axes (how it is mounted)
GRAVITY_SIGN = -1.0          # BNO055 gravity vector reads +9.81 "up" at rest -> -1 makes it point down

LEVEL_GRAVITY = np.array([0.0, 0.0, -1.0])
NO_ROTATION = np.zeros(3)


def imu_to_body(imu):
    """SerialParser IMU [gx, gy, gz (m/s^2), wx, wy, wz (rad/s)] -> (unit gravity, gyro) in the body
    frame, or None if the gravity vector is zero (IMU not calibrated / not ready)."""
    g = IMU_TO_BODY @ (GRAVITY_SIGN * np.asarray(imu[:3], dtype=float))
    norm = np.linalg.norm(g)
    if norm < 1e-3:
        return None
    return g / norm, IMU_TO_BODY @ np.asarray(imu[3:], dtype=float)


# ================================================================
#  links: imu() -> (grav, gyro) or None if nothing new, send(q), close()
# ================================================================
class SerialLink:
    """The real robot, through the SerialParser helpers."""

    def __init__(self, port, baud, want_imu):
        sp.PORT, sp.BAUD = port, baud
        self.ser = self.open_port()
        self.seen = None                         # last SerialParser.latest_imu object we used
        self.has_imu = want_imu and self.detect_imu()

    @staticmethod
    def open_port():
        """Like SerialParser.open_port(), but the boot drain has a time limit: when the ESP32
        streams IMU lines the port never goes quiet, and open_port() would loop forever."""
        try:
            ser = serial.Serial(sp.PORT, sp.BAUD, timeout=0.1)
        except serial.SerialException as e:
            raise SystemExit(f"Could not open {sp.PORT}: {e}\n"
                             "Plugged in? Right port (--port)? PlatformIO monitor closed?")
        time.sleep(BOOT_WAIT_S)
        t_end = time.time() + BOOT_DRAIN_S
        while time.time() < t_end:
            line = sp.read_line(ser)
            if line == "":
                break
            if sp.parse_imu(line) is None:       # boot text; IMU lines are kept quiet
                print("boot:", line)
            else:
                sp.latest_imu = sp.parse_imu(line)
        return ser

    def detect_imu(self):
        t_end = time.time() + IMU_DETECT_S
        while time.time() < t_end:
            if sp.read_imu(self.ser) is not None and imu_to_body(sp.latest_imu) is not None:
                print(">> IMU found")
                return True
            time.sleep(0.01)
        print(f">> no IMU data within {IMU_DETECT_S:.1f} s - running WITHOUT IMU")
        return False

    def imu(self):
        """Newest IMU reading since the last call, None if nothing new arrived."""
        sp.read_imu(self.ser)
        latest = sp.latest_imu
        if latest is None or latest is self.seen:  # parse_imu makes a new list per line
            return None
        self.seen = latest
        return imu_to_body(latest)

    def send(self, q):
        """12 MuJoCo joint angles [rad] -> SerialParser converts + sends; also collects IMU lines."""
        sp.send_angles(self.ser, [float(a) for a in q])

    def close(self):
        self.ser.close()


class DryRunLink:
    """No hardware: no IMU, prints the pulses SerialParser would send, once a second."""

    has_imu = False

    def __init__(self):
        self.n = 0

    def imu(self):
        return None

    def send(self, q):
        if self.n % sp.RATE_HZ == 0:
            pulses = sp.rad_to_pulse(sp.sim_to_angles([float(a) for a in q]))
            print(",".join(str(p) for p in pulses))
        self.n += 1

    def close(self):
        pass


def update_twin(twin, q, dt, stop_if_closed=True):
    """Mirror the sent angles + newest IMU reading in the digital twin (no-op without one)."""
    if twin is None:
        return
    twin.update(q, sp.latest_imu, dt)            # latest_imu: raw SerialParser format, None = level
    if not twin.sync() and stop_if_closed:
        raise QuitRequested("digital twin window closed")


# ================================================================
#  control loop
# ================================================================
def run(link, policy, gamepad=None, twin=None):
    dt = sp.CYCLE_TIME
    if abs(policy.control_dt - dt) > 1e-9:
        print(f">> WARNING: policy runs at {1 / policy.control_dt:.0f} Hz, serial loop at {sp.RATE_HZ} Hz")
    max_step = MAX_JOINT_SPEED * dt

    use_imu = link.has_imu
    if not use_imu:
        print(">> no IMU: level fake IMU, tilt / IMU-timeout stops are OFF - keep the robot on a stand")
    grav, gyro = LEVEL_GRAVITY.copy(), NO_ROTATION.copy()

    q = np.array(sp.SIM_HOME, dtype=float)       # the pose the robot boots into (HOME_US)
    print(f">> standing for {STAND_S:.0f} s, then the gait starts (command: stand)")
    print("Drive (" + __doc__.split("Drive (")[1].strip())

    fallen = False
    t_start = last_imu = time.perf_counter()
    clock = t_start
    try:
        while True:
            now = time.perf_counter()

            if use_imu:
                reading = link.imu()
                if reading is not None:
                    grav, gyro = reading
                    last_imu = now
                elif now - last_imu > IMU_TIMEOUT_S:
                    print(">> IMU stopped sending - stopping")
                    break
                if grav[2] > TILT_STOP:
                    print(">> robot tilted too far - stopping")
                    fallen = True
                    break

            read_keyboard(policy)
            if gamepad is not None:
                cmd = gamepad.read_command()
                if cmd is not None:
                    policy.set_command(cmd)
                    print(f">> gamepad (vx, vy, wz) = ({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f})")

            target = policy.stand() if now - t_start < STAND_S else policy.step(grav, gyro)
            q = q + np.clip(target - q, -max_step, max_step)       # rate limit
            link.send(q)
            update_twin(twin, q, dt)

            # fixed-rate clock, no catch-up burst after a slow cycle
            elapsed = time.perf_counter() - clock
            if elapsed < dt:
                time.sleep(dt - elapsed)
                clock += dt
            else:
                clock = time.perf_counter()

    except KeyboardInterrupt:
        print("\n>> Ctrl+C")
    except QuitRequested as e:
        print(f">> {e} - stopping")
    finally:
        try:
            if fallen:
                # no relax command in the firmware: stop sending so the legs don't push the ground
                print(">> fallen: servos hold their last position")
            else:
                stand = policy.stand()
                for _ in range(int(SHUTDOWN_HOLD_S * sp.RATE_HZ)):
                    q = q + np.clip(stand - q, -max_step, max_step)
                    link.send(q)
                    update_twin(twin, q, dt, stop_if_closed=False)
                    time.sleep(dt)
                print(">> stopped in the stand pose")
        finally:
            link.close()
            if gamepad is not None:
                gamepad.close()
            if twin is not None:
                twin.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=sp.PORT, help=f"ESP32 serial port (default {sp.PORT})")
    parser.add_argument("--baud", type=int, default=sp.BAUD)
    parser.add_argument("--model", default=str(MODEL_PATH), help="trained model or checkpoint")
    parser.add_argument("--plain", action="store_true", help="plain paper gait, no network")
    parser.add_argument("--gait", choices=list(GAITS), default="trot", help="the gait the model was trained with")
    parser.add_argument("--no-imu", action="store_true", help="ignore the IMU even if one is connected")
    parser.add_argument("--dry-run", action="store_true", help="no ESP32: print the pulses once a second")
    parser.add_argument("--gamepad", nargs="?", const="/dev/input/js0", default=None, metavar="DEVICE",
                        help="drive with an Xbox controller (default device /dev/input/js0)")
    parser.add_argument("--gamepad-mix", action="store_true",
                        help="gamepad: allow combined moves (not seen in training)")
    parser.add_argument("--dtwin", action="store_true",
                        help="mirror servo commands + IMU in the MuJoCo digital twin")
    args = parser.parse_args()

    policy = GaitPolicy(args.model, args.plain, args.gait)
    gamepad = open_gamepad(args.gamepad, args.gamepad_mix) if args.gamepad else None
    link = DryRunLink() if args.dry_run else SerialLink(args.port, args.baud, not args.no_imu)
    twin = None
    if args.dtwin:
        # imported here: digitaltwin imports this module (circular at the top), and needs MuJoCo + a display
        from sim.digitaltwin import DigitalTwin
        twin = DigitalTwin()
    run(link, policy, gamepad, twin)


if __name__ == "__main__":
    main()

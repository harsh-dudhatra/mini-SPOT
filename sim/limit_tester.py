"""Type servo pulses, the real Mini-SPOT moves. For finding / checking MIN_US, HOME_US and MAX_US.

Every pulse is clamped to SerialParser.MIN_US .. MAX_US before it is sent, and the servos move
there slowly (--ramp us per 20 ms cycle) instead of jumping. The current pose is re-sent at 50 Hz.

    python -m sim.limit_tester --port /host-dev/ttyUSB0
    python -m sim.limit_tester --dry-run              # no ESP32: only prints what it would send
    python -m sim.limit_tester --dtwin                # also show the pose in the MuJoCo digital twin
    python -m sim.limit_tester --dry-run --dtwin      # try pulses on the twin only, no robot

--dtwin: sim/digitaltwin.py shows the pulses being sent (converted back to MuJoCo angles with
SerialParser.pulse_to_sim) and the IMU lines the ESP32 sends back. Closing its window = q.

Type + Enter:
    frth 1400        one joint: leg (fr fl rr rl) + joint (sh th ca), or its index 0-11
    7 1400           same, by index (0 = FR shoulder ... 11 = RL calf)
    frth +50         move one joint relative to where it is now
    1525,1150,...    all 12 pulses at once (FR, FL, RR, RL; shoulder, thigh, calf)
    h                all joints to HOME_US
    p                print the current pulses
    l                list the limits
    q                back to HOME_US and quit (Ctrl+C does the same)
"""
import argparse
import select
import sys
import time

import serial

from sim import SerialParser as sp

LEGS = ["fr", "fl", "rr", "rl"]
JOINTS = ["sh", "th", "ca"]
NAMES = [leg + joint for leg in LEGS for joint in JOINTS]       # frsh, frth, frca, flsh, ...
BOOT_WAIT_S = 2.0          # opening the port resets the ESP32
BOOT_DRAIN_S = 1.0         # max time spent printing boot output (IMU lines never let it go quiet)


def clamp(i, us):
    """Pulse for joint i, kept inside MIN_US[i] .. MAX_US[i]."""
    return max(sp.MIN_US[i], min(sp.MAX_US[i], int(round(us))))


def clamp_warn(i, us):
    """Clamp and say so if the value was outside the limits."""
    safe = clamp(i, us)
    if safe != round(us):
        print(f"  {NAMES[i]}: {us:.0f} is outside {sp.MIN_US[i]}..{sp.MAX_US[i]} -> {safe}")
    return safe


def joint_index(text):
    """'frth', 'FR_th', 'fr th' or '1' -> 1; None if unknown."""
    text = text.lower().replace("_", "").replace(" ", "")
    if text.isdigit() and int(text) < 12:
        return int(text)
    return NAMES.index(text) if text in NAMES else None


def show(pulses, title="pulses"):
    print(f"  {title}:")
    for leg in range(4):
        row = "  ".join(f"{NAMES[3 * leg + j]} {pulses[3 * leg + j]:4d}" for j in range(3))
        print(f"    {row}")


def show_limits():
    print("  joint   index   MIN   HOME    MAX")
    for i in range(12):
        print(f"  {NAMES[i]:6} {i:5d}  {sp.MIN_US[i]:5d}  {sp.HOME_US[i]:5d}  {sp.MAX_US[i]:5d}")


def parse(line, current):
    """One typed line -> new 12-pulse target (clamped), a command word, "error" (already explained),
    or None if not understood."""
    line = line.strip().lower()
    if line in ("h", "p", "l", "q"):
        return line
    if "," in line:                                   # all 12 at once
        parts = [p for p in line.split(",") if p.strip()]
        if len(parts) != 12:
            print(f"  need 12 values, got {len(parts)}")
            return "error"
        try:
            return [clamp_warn(i, float(p)) for i, p in enumerate(parts)]
        except ValueError:
            print("  not numbers")
            return "error"
    parts = line.rsplit(maxsplit=1)                   # "<joint> <us>"
    if len(parts) != 2:
        return None
    i = joint_index(parts[0])
    if i is None:
        print(f"  unknown joint '{parts[0]}' (use e.g. frth, rlca or 0-11; 'l' lists them)")
        return "error"
    try:
        value = float(parts[1])
    except ValueError:
        print(f"  '{parts[1]}' is not a number")
        return "error"
    target = list(current)
    target[i] = clamp_warn(i, current[i] + value if parts[1][0] in "+-" else value)
    return target


# ================================================================
#  serial
# ================================================================
class Link:
    def __init__(self, port, baud, dry_run):
        self.dry_run = dry_run
        self.ser = None
        self.imu = None                                # newest IMU reading, for the digital twin
        if dry_run:
            return
        try:
            self.ser = serial.Serial(port, baud, timeout=0.1)
        except serial.SerialException as e:
            raise SystemExit(f"Could not open {port}: {e}\n"
                             "Plugged in? Right port (--port)? PlatformIO monitor closed?")
        time.sleep(BOOT_WAIT_S)
        t_end = time.time() + BOOT_DRAIN_S
        while time.time() < t_end:
            line = sp.read_line(self.ser)
            if line == "":
                break
            if sp.parse_imu(line) is None:
                print("boot:", line)
        self.ser.timeout = 0

    def send(self, pulses):
        """12 pulses, clamped once more right before they leave."""
        pulses = [clamp(i, us) for i, us in enumerate(pulses)]
        if self.dry_run:
            return
        self.ser.write((",".join(str(us) for us in pulses) + "\n").encode())
        while self.ser.in_waiting:                     # print rejections, keep IMU, ignore OK
            reply = sp.read_line(self.ser)
            if reply.startswith("Err"):
                print("  ESP32:", reply)
                continue
            imu = sp.parse_imu(reply)
            if imu is not None:
                self.imu = imu

    def close(self):
        if self.ser is not None:
            self.ser.close()


# ================================================================
#  loop
# ================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=sp.PORT, help=f"ESP32 serial port (default {sp.PORT})")
    ap.add_argument("--baud", type=int, default=sp.BAUD)
    ap.add_argument("--ramp", type=float, default=10.0,
                    help="max pulse change per 20 ms cycle in us (default 10 = 500 us/s)")
    ap.add_argument("--dry-run", action="store_true", help="no ESP32: only print what would be sent")
    ap.add_argument("--dtwin", action="store_true", help="show the pose + IMU in the MuJoCo digital twin")
    args = ap.parse_args()

    twin = None
    if args.dtwin:
        from sim.digitaltwin import DigitalTwin        # needs MuJoCo + a display, so only when asked
        twin = DigitalTwin()
    link = Link(args.port, args.baud, args.dry_run)
    current = [float(us) for us in sp.HOME_US]        # the pose the ESP32 boots into
    target = list(sp.HOME_US)
    dt = sp.CYCLE_TIME
    print("Type + Enter:" + __doc__.split("Type + Enter:")[1].rstrip())
    show_limits()
    print("starting at HOME_US")

    def step():
        """Move `current` one ramp step towards `target`, send it and mirror it in the twin.
        Returns False once the twin window is closed."""
        for i in range(12):
            current[i] += max(-args.ramp, min(args.ramp, target[i] - current[i]))
        link.send(current)
        if twin is None:
            return True
        twin.update(sp.pulse_to_sim([clamp(i, us) for i, us in enumerate(current)]), link.imu, dt)
        return twin.sync()

    def reached():
        return all(abs(target[i] - current[i]) < 0.5 for i in range(12))

    moving = False
    try:
        while True:
            t0 = time.perf_counter()
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if line == "":                         # stdin closed
                    break
                result = parse(line, [round(c) for c in current])
                if result == "q":
                    break
                elif result == "h":
                    target = list(sp.HOME_US)
                elif result == "p":
                    show([round(c) for c in current], "now")
                elif result == "l":
                    show_limits()
                elif isinstance(result, list):
                    target = result
                elif result is None and line.strip():
                    print("  not understood - see the help at the top ('l' lists joints)")
                if isinstance(result, list) or result == "h":
                    moving = True

            if not step():
                print(">> digital twin window closed")
                break
            if moving and reached():
                moving = False
                show([round(c) for c in current], "reached" + (" (dry run, nothing sent)" if args.dry_run else ""))

            sleep = dt - (time.perf_counter() - t0)
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        print()
    finally:
        try:
            print(">> back to HOME_US")
            target = list(sp.HOME_US)
            while not reached():
                step()
                time.sleep(dt)
        finally:
            link.close()
            if twin is not None:
                twin.close()


if __name__ == "__main__":
    main()

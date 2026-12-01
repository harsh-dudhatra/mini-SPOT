"""Harsh's serial-parser/walk_test.py, but through ROS: publishes /leg_xx/joint_commands.

Same trot (FR+RL, FL+RR), same amplitudes in us, converted to radians so the
firmware turns them back into exactly the same pulses.
TEST IN THE AIR FIRST (robot on a box, feet off the ground).

    ros2 run mini_spot_ros walk_test
    ros2 run mini_spot_ros walk_test --ros-args -p walk_time:=10.0
"""
import math
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from mini_spot_ros.leg_commands import LegCommandPublisher
from mini_spot_ros.robot_config import pulse_offset_to_rad

THIGH_AMP = 80                 # us, thigh swings home +- this
CALF_AMP = [150, 150, 100, 150]  # us per leg FR, FL, RR, RL (RR limited until repaired)
PHASE = [0.0, 0.5, 0.5, 0.0]     # FR+RL together, FL+RR half a step later
# copied from walk_test.py; Harsh marked these as a guess, check in the air
THIGH_SIGN = [-1, +1, -1, +1]
CALF_SIGN = [-1, +1, -1, +1]


def offsets_at(t, walk_time, ramp_time, step_period):
    """12 pulse offsets (us from HOME_US) at time t, same maths as walk_test.py pose_at()"""
    ramp = max(0.0, min(1.0, t / ramp_time, (walk_time - t) / ramp_time))
    offsets = [0.0] * 12  # shoulders stay at home
    for leg in range(4):
        angle = 2 * math.pi * (t / step_period + PHASE[leg])
        thigh = -math.cos(angle)
        lift = max(0.0, math.sin(angle))
        offsets[3 * leg + 1] = round(THIGH_SIGN[leg] * ramp * THIGH_AMP * thigh)
        offsets[3 * leg + 2] = round(CALF_SIGN[leg] * ramp * CALF_AMP[leg] * lift)
    return offsets


class WalkTest(Node):
    def __init__(self):
        super().__init__("walk_test")
        self.walk_time = self.declare_parameter("walk_time", 20.0).value
        self.ramp_time = self.declare_parameter("ramp_time", 1.0).value
        self.step_period = self.declare_parameter("step_period", 1.0).value
        rate_hz = self.declare_parameter("rate_hz", 50.0).value
        self.pub = LegCommandPublisher(self)
        self.start = self.get_clock().now()
        self.home_ticks = 0
        self.timer = self.create_timer(1.0 / rate_hz, self.tick)
        self.get_logger().info(f"walking for {self.walk_time} s, Ctrl+C to stop")

    def tick(self):
        t = (self.get_clock().now() - self.start).nanoseconds / 1e9
        if t > self.walk_time:
            # stand at home for a few ticks: the firmware moves max 100 us per command
            offsets = [0.0] * 12
            self.home_ticks += 1
            if self.home_ticks > 10:
                self.get_logger().info("back at home")
                raise SystemExit
        else:
            offsets = offsets_at(t, self.walk_time, self.ramp_time, self.step_period)
        data = [pulse_offset_to_rad(i, offsets[i]) for i in range(12)]
        self.pub.publish(data)


def main():
    rclpy.init()
    node = WalkTest()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):  # Ctrl+C
        pass
    finally:
        # ros2 launch forwards Ctrl+C, so a 2nd SIGINT can arrive during cleanup: ignore it
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

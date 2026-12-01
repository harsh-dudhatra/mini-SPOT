"""Publish the home pose to all 4 legs (/leg_xx/joint_commands) at 50 Hz.

    ros2 run mini_spot_ros home_pose
    ros2 run mini_spot_ros home_pose --ros-args -p duration_s:=3.0

Keeps the servos on (the firmware watchdog turns them off ~300 ms after the
last command). Ctrl+C stops it; the servos go limp shortly after.
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from mini_spot_ros.leg_commands import LegCommandPublisher
from mini_spot_ros.robot_config import SIM_HOME


class HomePose(Node):
    def __init__(self):
        super().__init__("home_pose")
        self.rate_hz = self.declare_parameter("rate_hz", 50.0).value
        self.duration_s = self.declare_parameter("duration_s", 0.0).value  # 0 = forever
        self.pub = LegCommandPublisher(self)
        self.start = self.get_clock().now()
        self.timer = self.create_timer(1.0 / self.rate_hz, self.tick)
        self.get_logger().info(f"publishing home pose at {self.rate_hz} Hz")

    def tick(self):
        elapsed = (self.get_clock().now() - self.start).nanoseconds / 1e9
        if self.duration_s > 0 and elapsed > self.duration_s:
            self.get_logger().info("done")
            raise SystemExit
        self.pub.publish(SIM_HOME)


def main():
    rclpy.init()
    node = HomePose()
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

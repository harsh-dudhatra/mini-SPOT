"""Move each of the 12 servos on its own: one topic per joint.

    ros2 run mini_spot_ros joint_controller
    ros2 topic pub --once /joint/FR_thigh_joint std_msgs/msg/Float64 "{data: 0.8}"

Topics (std_msgs/Float64, angle in rad, same sim angles as everywhere else):
    /joint/FR_hip_joint  /joint/FR_thigh_joint  /joint/FR_calf_joint
    /joint/FL_...        /joint/RR_...          /joint/RL_...

The ESP32 only takes whole legs and only switches the servos on while all 4 legs get
commands, so this node keeps a target for all 12 joints and streams all 4 legs at 50 Hz.
A message on /joint/<name> changes only that joint's target; the other 11 hold.

Safety:
  * Nothing is sent until the first /joint/* message arrives, so starting the node
    alone does not switch the servos on.
  * It starts from the angles the legs report (/leg_xx/joint_states), or the home
    pose if none were received, and moves each joint at most max_speed (rad/s).
  * Values outside the servo limits (MIN_US..MAX_US) are rejected with a warning.
  * Ctrl+C stops the stream; the firmware watchdog turns all servos off ~300 ms later.
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from mini_spot_ros.leg_commands import LegCommandPublisher
from mini_spot_ros.robot_config import (JOINT_NAMES, LEGS, MAX_US, MIN_US, SIM_HOME,
                                        rad_to_pulse)


class JointController(Node):
    def __init__(self):
        super().__init__("joint_controller")
        self.rate_hz = self.declare_parameter("rate_hz", 50.0).value
        self.max_speed = self.declare_parameter("max_speed", 1.0).value  # rad/s per joint
        self.pub = LegCommandPublisher(self)
        self.current = list(SIM_HOME)  # what is sent to the legs
        self.target = None             # set from current on the first command
        self.active = False

        for i, name in enumerate(JOINT_NAMES):
            self.create_subscription(Float64, f"joint/{name}", lambda msg, i=i: self.on_joint(i, msg), 10)
        self.state_subs = [self.create_subscription(JointState, f"{leg}/joint_states", self.on_state,
                                                    qos_profile_sensor_data) for leg in LEGS]
        self.create_timer(1.0 / self.rate_hz, self.tick)
        self.get_logger().info("waiting for a command on /joint/<name> (nothing is sent before that)")

    def on_state(self, msg):
        # before the first command: track where the legs are, so the stream starts there
        if self.active:
            return
        for name, pos in zip(msg.name, msg.position):
            if name in JOINT_NAMES:
                self.current[JOINT_NAMES.index(name)] = pos

    def on_joint(self, i, msg):
        pulse = rad_to_pulse(i, msg.data)
        if not MIN_US[i] <= pulse <= MAX_US[i]:
            self.get_logger().warn(f"rejected {JOINT_NAMES[i]} = {msg.data:.3f} rad "
                                   f"({pulse} us, allowed {MIN_US[i]}-{MAX_US[i]})")
            return
        if not self.active:
            self.active = True
            self.target = list(self.current)
            for sub in self.state_subs:
                self.destroy_subscription(sub)
            self.get_logger().info("first command: streaming all 4 legs, servos switch on")
        self.target[i] = msg.data
        self.get_logger().info(f"{JOINT_NAMES[i]} -> {msg.data:.3f} rad ({pulse} us)")

    def tick(self):
        if not self.active:
            return
        step = self.max_speed / self.rate_hz
        for i in range(len(self.current)):
            self.current[i] += max(-step, min(step, self.target[i] - self.current[i]))
        self.pub.publish(self.current)


def main():
    rclpy.init()
    node = JointController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C
        pass
    finally:
        # ros2 launch forwards Ctrl+C, so a 2nd SIGINT can arrive during cleanup: ignore it
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

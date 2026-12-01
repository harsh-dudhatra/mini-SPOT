"""Stand-in for the ESP32 firmware, for testing on a laptop with no robot.

Starts the same 5 nodes as the firmware (leg_fr, leg_fl, leg_rr, leg_rl, imu)
with the same topics, the same per-leg limit and step checks, and the same
global watchdog as firmware/microros/main.cpp. IMU is fake: level and still.

    ros2 run mini_spot_ros fake_esp32
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String

from mini_spot_ros.robot_config import (HOME_US, JOINT_NAMES, JOINTS_PER_LEG, LEGS, MAX_US,
                                        MIN_US, SIGN, SIM_HOME, US_PER_RAD, leg_joints,
                                        rad_to_pulse)

MAX_STEP = 100
WATCHDOG_S = 0.3


class Servos:
    """What the PCA9685 is on the robot: 12 pulses and ONE output-enable pin for all."""

    def __init__(self, clock, logger):
        self.clock = clock
        self.logger = logger
        self.pulse = list(HOME_US)
        self.outputs_on = False
        self.last_command = [None] * len(LEGS)

    def all_legs_fresh(self):
        now = self.clock.now()
        return all(t is not None and (now - t).nanoseconds / 1e9 <= WATCHDOG_S for t in self.last_command)

    def commanded(self, leg):
        self.last_command[leg] = self.clock.now()
        if not self.outputs_on and self.all_legs_fresh():
            self.outputs_on = True
            self.logger.info("all 4 legs commanded: servos ON")

    def watchdog(self):
        if self.outputs_on and not self.all_legs_fresh():
            self.outputs_on = False
            self.logger.info("watchdog: a leg got no command for 300 ms, all servos OFF")


class FakeLeg(Node):
    def __init__(self, leg, servos):
        super().__init__(LEGS[leg])
        self.leg = leg
        self.servos = servos
        self.joints = list(leg_joints(leg))
        self.create_subscription(Float64MultiArray, f"{LEGS[leg]}/joint_commands", self.on_command,
                                 qos_profile_sensor_data)
        self.joint_pub = self.create_publisher(JointState, f"{LEGS[leg]}/joint_states", qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "spot/status", 10)
        self.create_timer(0.02, self.tick)

    def status(self, text):
        self.get_logger().warn(text)
        self.status_pub.publish(String(data=text))

    def on_command(self, msg):
        if len(msg.data) != JOINTS_PER_LEG:
            self.status(f"Err: {LEGS[self.leg]} needs 3 values (hip, thigh, calf)")
            return
        target = [rad_to_pulse(i, msg.data[j]) for j, i in enumerate(self.joints)]
        for j, i in enumerate(self.joints):
            if not MIN_US[i] <= target[j] <= MAX_US[i]:
                self.status(f"Err: {JOINT_NAMES[i]} out of limit ({target[j]} us, allowed {MIN_US[i]}-{MAX_US[i]})")
                return
        pulse = self.servos.pulse
        for j, i in enumerate(self.joints):
            pulse[i] += max(-MAX_STEP, min(MAX_STEP, target[j] - pulse[i]))
        self.servos.commanded(self.leg)

    def tick(self):
        if self.leg == 0:
            self.servos.watchdog()  # one watchdog for all legs, like the firmware
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = [JOINT_NAMES[i] for i in self.joints]
        js.position = [SIM_HOME[i] + SIGN[i] * (self.servos.pulse[i] - HOME_US[i]) / US_PER_RAD
                       for i in self.joints]
        self.joint_pub.publish(js)


class FakeImu(Node):
    def __init__(self):
        super().__init__("imu")
        self.imu_pub = self.create_publisher(Imu, "imu/data", qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "spot/status", 10)
        self.create_timer(0.02, self.tick)

    def tick(self):
        imu = Imu()
        imu.header.stamp = self.get_clock().now().to_msg()
        imu.header.frame_id = "imu_link"
        imu.orientation.w = 1.0
        imu.linear_acceleration.z = 9.81
        self.imu_pub.publish(imu)


def main():
    rclpy.init()
    imu = FakeImu()
    servos = Servos(imu.get_clock(), imu.get_logger())
    nodes = [FakeLeg(leg, servos) for leg in range(len(LEGS))] + [imu]
    executor = SingleThreadedExecutor()
    for n in nodes:
        executor.add_node(n)
    imu.get_logger().info("fake ESP32 running (no hardware): nodes " + ", ".join(LEGS) + ", imu")
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C
        pass
    finally:
        # ros2 launch forwards Ctrl+C, so a 2nd SIGINT can arrive during cleanup: ignore it
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for n in nodes:
            n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

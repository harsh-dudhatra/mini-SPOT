"""Stand-in for the ESP32 firmware, for testing on a laptop with no robot.

Same topics, same limit and step checks as firmware/microros/main.cpp.
IMU is fake: level and still.

    ros2 run mini_spot_ros fake_esp32
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String

from mini_spot_ros.robot_config import (HOME_US, JOINT_NAMES, MAX_US, MIN_US,
                                        SIGN, SIM_HOME, US_PER_RAD, rad_to_pulse)

MAX_STEP = 100
WATCHDOG_S = 0.3


class FakeEsp32(Node):
    def __init__(self):
        super().__init__("mini_spot_esp32")
        self.pulse = list(HOME_US)
        self.outputs_on = False
        self.last_command = None
        self.create_subscription(Float64MultiArray, "joint_commands", self.on_command, qos_profile_sensor_data)
        self.joint_pub = self.create_publisher(JointState, "joint_states", qos_profile_sensor_data)
        self.imu_pub = self.create_publisher(Imu, "imu/data", qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "spot/status", 10)
        self.create_timer(0.02, self.tick)
        self.get_logger().info("fake ESP32 running (no hardware)")

    def status(self, text):
        self.get_logger().warn(text)
        self.status_pub.publish(String(data=text))

    def on_command(self, msg):
        if len(msg.data) != 12:
            self.status("Err: need 12 values")
            return
        target = [rad_to_pulse(i, msg.data[i]) for i in range(12)]
        for i in range(12):
            if not MIN_US[i] <= target[i] <= MAX_US[i]:
                self.status(f"Err: {JOINT_NAMES[i]} out of limit ({target[i]} us, allowed {MIN_US[i]}-{MAX_US[i]})")
                return
        for i in range(12):
            step = max(-MAX_STEP, min(MAX_STEP, target[i] - self.pulse[i]))
            self.pulse[i] += step
        self.last_command = self.get_clock().now()
        if not self.outputs_on:
            self.outputs_on = True
            self.get_logger().info("servos ON")

    def tick(self):
        now = self.get_clock().now()
        if self.outputs_on and (now - self.last_command).nanoseconds / 1e9 > WATCHDOG_S:
            self.outputs_on = False
            self.get_logger().info("watchdog: servos OFF")
        js = JointState()
        js.header.stamp = now.to_msg()
        js.name = list(JOINT_NAMES)
        js.position = [SIM_HOME[i] + SIGN[i] * (self.pulse[i] - HOME_US[i]) / US_PER_RAD for i in range(12)]
        self.joint_pub.publish(js)
        imu = Imu()
        imu.header.stamp = now.to_msg()
        imu.header.frame_id = "imu_link"
        imu.orientation.w = 1.0
        imu.linear_acceleration.z = 9.81
        self.imu_pub.publish(imu)


def main():
    rclpy.init()
    node = FakeEsp32()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

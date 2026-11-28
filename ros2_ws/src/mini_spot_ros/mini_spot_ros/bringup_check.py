"""Integration-day check: is the ESP32 talking ROS 2?

Listens for a few seconds, then prints PASS/FAIL for each topic and its rate.
Sends nothing, so it cannot move the robot.

    ros2 run mini_spot_ros bringup_check
    ros2 run mini_spot_ros bringup_check --ros-args -p seconds:=10.0
"""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String

TARGET_HZ = 50.0
MIN_OK_HZ = 40.0  # below this the link is probably too slow (raise the baud rate)


class BringupCheck(Node):
    def __init__(self):
        super().__init__("bringup_check")
        self.seconds = self.declare_parameter("seconds", 5.0).value
        self.counts = {"/imu/data": 0, "/joint_states": 0}
        self.last = {}
        self.status = []
        # the ESP32 publishes best effort, so subscribe with the sensor-data QoS
        self.create_subscription(Imu, "imu/data", lambda m: self.got("/imu/data", m), qos_profile_sensor_data)
        self.create_subscription(JointState, "joint_states", lambda m: self.got("/joint_states", m), qos_profile_sensor_data)
        self.create_subscription(String, "spot/status", lambda m: self.status.append(m.data), 10)

    def got(self, topic, msg):
        self.counts[topic] += 1
        self.last[topic] = msg


def main():
    rclpy.init()
    node = BringupCheck()
    print(f"listening for {node.seconds} s ...")
    end = time.monotonic() + node.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)

    ok = True
    for topic, n in node.counts.items():
        hz = n / node.seconds
        good = hz >= MIN_OK_HZ
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {topic:15s} {hz:5.1f} Hz (target {TARGET_HZ:.0f})")

    imu = node.last.get("/imu/data")
    if imu is not None:
        q = imu.orientation
        a = imu.linear_acceleration
        print(f"      imu quaternion w={q.w:.2f} x={q.x:.2f} y={q.y:.2f} z={q.z:.2f}, "
              f"accel |a|={((a.x**2 + a.y**2 + a.z**2) ** 0.5):.2f} m/s^2 (about 9.8 when still)")
    js = node.last.get("/joint_states")
    if js is not None:
        print("      joints: " + ", ".join(f"{n}={p:.2f}" for n, p in zip(js.name, js.position)))

    for s in node.status:
        print(f"      status: {s}")
    if not ok:
        print("Nothing at all? Is the agent running and the ESP32 connected (ros2 node list)?")
        print("Low rate? Try 921600 baud: BAUD in firmware/microros/main.cpp and -b for the agent.")
    print("RESULT:", "PASS" if ok else "FAIL")

    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()

"""Integration-day check: is the ESP32 talking ROS 2?

Listens for a few seconds, then prints PASS/FAIL for each of the 5 ESP32 nodes
and each topic with its rate. Sends nothing, so it cannot move the robot.

    ros2 run mini_spot_ros bringup_check
    ros2 run mini_spot_ros bringup_check --ros-args -p seconds:=10.0
"""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String

from mini_spot_ros.robot_config import LEGS

TARGET_HZ = 50.0
MIN_OK_HZ = 40.0  # below this the link is probably too slow (check the baud rate)
ESP32_NODES = LEGS + ["imu"]


class BringupCheck(Node):
    def __init__(self):
        super().__init__("bringup_check")
        self.seconds = self.declare_parameter("seconds", 5.0).value
        self.counts = {}
        self.last = {}
        self.status = []
        # the ESP32 publishes best effort, so subscribe with the sensor-data QoS
        for leg in LEGS:
            self.listen(JointState, f"/{leg}/joint_states")
        self.listen(Imu, "/imu/data")
        self.create_subscription(String, "spot/status", lambda m: self.status.append(m.data), 10)

    def listen(self, msg_type, topic):
        self.counts[topic] = 0
        self.create_subscription(msg_type, topic, lambda m: self.got(topic, m), qos_profile_sensor_data)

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
    running = set(node.get_node_names())
    for name in ESP32_NODES:
        good = name in running
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  node /{name}")
    for topic, n in node.counts.items():
        hz = n / node.seconds
        good = hz >= MIN_OK_HZ
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {topic:22s} {hz:5.1f} Hz (target {TARGET_HZ:.0f})")

    imu = node.last.get("/imu/data")
    if imu is not None:
        q = imu.orientation
        a = imu.linear_acceleration
        print(f"      imu quaternion w={q.w:.2f} x={q.x:.2f} y={q.y:.2f} z={q.z:.2f}, "
              f"accel |a|={((a.x**2 + a.y**2 + a.z**2) ** 0.5):.2f} m/s^2 (about 9.8 when still)")
    for leg in LEGS:
        js = node.last.get(f"/{leg}/joint_states")
        if js is not None:
            print(f"      {leg}: " + ", ".join(f"{n}={p:.2f}" for n, p in zip(js.name, js.position)))

    for s in node.status:
        print(f"      status: {s}")
    if not ok:
        print("Nothing at all? Is the agent running and the ESP32 connected (ros2 node list)?")
        print("Low rate? BAUD in firmware/microros/main.cpp and the agent's -b must both be 921600.")
    print("RESULT:", "PASS" if ok else "FAIL")

    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()

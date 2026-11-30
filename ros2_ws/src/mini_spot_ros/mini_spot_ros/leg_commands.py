"""Send 12 joint angles as 4 leg commands: /leg_fr/joint_commands ... /leg_rl/joint_commands.

Each leg node on the ESP32 takes the 3 angles (rad) of its leg: hip, thigh, calf.
All 4 are published right after each other, so the legs stay in step.
"""
from std_msgs.msg import Float64MultiArray

from mini_spot_ros.robot_config import LEGS, leg_joints


class LegCommandPublisher:
    def __init__(self, node):
        self.pubs = [node.create_publisher(Float64MultiArray, f"{leg}/joint_commands", 10) for leg in LEGS]

    def publish(self, angles12):
        for leg, pub in enumerate(self.pubs):
            pub.publish(Float64MultiArray(data=[float(angles12[i]) for i in leg_joints(leg)]))

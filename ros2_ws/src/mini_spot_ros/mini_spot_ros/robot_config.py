"""Values shared by the test nodes. Must match firmware/microros/main.cpp.

Run firmware/microros/check_sync.py after Harsh changes any calibration value.
"""
import math

# one ROS 2 node per leg on the ESP32; topics /leg_xx/joint_commands and /leg_xx/joint_states
LEGS = ["leg_fr", "leg_fl", "leg_rr", "leg_rl"]
JOINTS_PER_LEG = 3  # hip, thigh, calf

# order of the 12 joints used everywhere (leg by leg, same as the firmware)
JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]

# sim pose (rad) that matches HOME_US on the real robot (serialParser.py)
SIM_HOME = [0.0, 0.687, -1.0,   # FR
            0.0, 0.687, -1.0,   # FL
            0.0, 0.687, -1.0,   # RR
            0.0, 0.687, -1.0]   # RL

# firmware conversion: pulse = HOME_US + SIGN * (rad - SIM_HOME) * US_PER_RAD
SIGN = [+1, -1, -1,
        +1, +1, +1,
        +1, -1, -1,
        +1, +1, +1]
US_PER_RAD = 2000 / math.pi  # UNVERIFIED 180 deg servo assumption

HOME_US = [1525, 1150, 1500,
           1650, 1700, 1500,
           1600, 1225, 1500,
           1500, 1700, 1500]
MIN_US = [1195, 740, 970,
          1050, 1100, 1150,
          1130, 1125, 1400,
          520, 1200, 1110]
MAX_US = [1975, 1840, 1870,
          2550, 1950, 2130,
          2510, 1325, 1600,
          1970, 2290, 1990]


def pulse_offset_to_rad(i, offset_us):
    """pulse offset from HOME_US (us) for joint i -> sim angle (rad) the firmware turns back into that pulse"""
    return SIM_HOME[i] + SIGN[i] * offset_us / US_PER_RAD


def rad_to_pulse(i, rad):
    """same formula as angleToPulse() in the firmware"""
    return HOME_US[i] + round(SIGN[i] * (rad - SIM_HOME[i]) * US_PER_RAD)


def leg_joints(leg):
    """indices (into the 12-joint lists) of the 3 joints of leg 0..3"""
    return range(leg * JOINTS_PER_LEG, (leg + 1) * JOINTS_PER_LEG)

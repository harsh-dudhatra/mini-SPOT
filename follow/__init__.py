"""
Person following with obstacle avoidance: depth camera -> map -> Dijkstra / A* -> walking command.

Plain Python + numpy only (no MuJoCo, no ROS), so the same code runs in the simulation
(sim_follow/) and on the robot. It only needs, every camera frame:

    depth image [m] + camera model          (D435i, or the MuJoCo virtual D435i)
    gravity direction in the body frame     (IMU)
    robot pose from odometry (x, y, yaw)
    the operator's box or pixel mask        (YOLO person detector, or the simulator)

and returns a command (vx, vy, wz) for the walking policy.

    obstacles.py   depth -> obstacle points + free space, floor and person removed
    grid_map.py    occupancy grid around the robot that forgets old obstacles, inflated cost map
    planner.py     Dijkstra / A* on the cost map
    follower.py    state machine (idle / following / searching) + path follower + emergency stop
    odometry.py    dead reckoning (x, y, yaw) from body velocities
"""
from .camera import CameraModel, level_rotation
from .follower import FollowConfig, PersonFollower
from .grid_map import OccupancyGrid
from .obstacles import Scan, person_position, scan_depth
from .odometry import Odometry
from .planner import plan_path

__all__ = ["CameraModel", "level_rotation", "FollowConfig", "PersonFollower", "OccupancyGrid",
           "Scan", "person_position", "scan_depth", "Odometry", "plan_path"]

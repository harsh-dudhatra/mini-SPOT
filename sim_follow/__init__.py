"""MuJoCo test world for the person follower (follow/): room with obstacles, a walking person,
and a virtual RealSense D435i on the robot's nose. Simulation only; on the robot this package is
replaced by the real camera, detector and odometry.

    python -m sim_follow.run_demo                     # watch it (default scenario: full course)
    python -m sim_follow.run_demo --scenario doorway  # one situation
    python -m sim_follow.run_demo --all               # every scenario, headless, results table
"""

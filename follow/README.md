# Person following with obstacle avoidance

The operator raises both arms → Mini-SPOT follows them at ~1.2 m, walking around obstacles,
using only the D435i depth camera, the IMU and odometry. Tested in MuJoCo first (`sim_follow/`);
the code in `follow/` is plain Python + numpy and runs unchanged on the robot.

```
 depth image ──► obstacles.py ──► grid_map.py ──────────► planner.py ──► follower.py ──► (vx, vy, wz)
 + IMU tilt      floor removed,    6 x 6 m map around      A* / Dijkstra   state machine,     to the walking
 + person box    person removed    the robot, forgets      to the person   path following,    policy
                                   old obstacles (10 s),                   emergency stop
 odometry ───────────────────────► grown by robot size
```

| File | What it does |
|---|---|
| `follow/camera.py` | Camera model: pixel + depth → point on the floor plan, using the camera mount and the IMU tilt |
| `follow/obstacles.py` | Depth image → obstacle points (floor, the followed person and the robot's own legs removed) + how far free space is visible in each direction |
| `follow/grid_map.py` | Occupancy grid around the robot: stamps obstacles, erases what is seen free, forgets after 10 s, ignores single noisy points; cost map with no-go zone (robot radius + margin) and a soft band |
| `follow/planner.py` | Dijkstra or A* (same shortest path; A* is faster) on the cost map |
| `follow/follower.py` | Idle / following / searching, goal = the person (predicted ahead when out of view), pure-pursuit path following, speed limits of the walking policy, emergency stop |
| `follow/odometry.py` | Dead reckoning x, y, yaw from body velocities |
| `follow/test_follow.py` | Unit tests on synthetic depth images |
| `sim_follow/scene.py` | MuJoCo room: walls, doorway, boxes, posts, a person; adds a D435i camera to the robot (the robot file itself is not changed) |
| `sim_follow/sim_camera.py` | Virtual D435i: color, depth with realistic noise, person pixel mask |
| `sim_follow/target.py` | Walking person: waypoints, pauses, raises both arms, can vanish |
| `sim_follow/run_demo.py` | Runs everything with the trained walking policy, live window + video, results table |

## Run it

```bash
python -m sim_follow.run_demo                       # full course, live window (q quits), video in logs/
python -m sim_follow.run_demo --scenario doorway    # open / box / doorway / corner / vanish / full
python -m sim_follow.run_demo --drift               # odometry 8 % too long + 0.01 rad/s gyro drift (pessimistic for a BNO055)
python -m sim_follow.run_demo --method dijkstra     # Dijkstra instead of A*
python -m sim_follow.run_demo --all                 # every scenario with and without drift -> table
python -m pytest follow -q                          # unit tests
```

Plain `python` is enough (no `mjpython`): the window is drawn with OpenCV. The window shows the
follow camera, what the robot's camera sees, the depth image and the robot's map with the path.

## Simulation vs robot

| | Simulation (now) | Robot (later) |
|---|---|---|
| Camera | virtual D435i (424x240, 89 x 58 deg, depth noise) | D435i |
| Person | pixel mask from MuJoCo ("Option A") | YOLO11n-pose box (Camera/ code on the `vision` branch) |
| Start | after the person held both arms up | gesture code: both arms up |
| Odometry | true velocities, optionally with drift | commanded speed + IMU yaw rate, or camera odometry |
| Walking | trained policy in MuJoCo | `sim/rl_deploy.py` with the same policy |

On the robot only the inputs change: call `scan_depth`, `person_position` and
`PersonFollower.update` every camera frame and send the returned command to the walking policy.

## Settings to check on the real robot

- Camera mount: `CAM_POS` / `CAM_TILT_DEG` in `sim_follow/scene.py` (now: nose, 5 cm above the
  trunk centre, tilted 10° down). Mounted this low, the camera sees only the legs of a person
  1.5 m away — fine for following, but the gesture detection needs the upper body
  (tilt the camera up or mount it higher, then re-check the floor blind zone).
- `FollowConfig` in `follow/follower.py`: follow distance, robot radius + margin
  (`lethal_radius`), speed limits, emergency-stop distance.

# Mini-SPOT: Vision and Navigation

Mini-SPOT **sees people, understands body gestures, and follows its operator around obstacles**
using an Intel RealSense D435i depth camera. This branch adds two parts on top of the walking
policy from `rl-gait`:

| Part | Folder | Status |
|---|---|---|
| **Vision:** person detection, body skeleton, gesture commands, distance from depth | [`Camera/`](Camera/README.md) | runs on the Mac (webcam / video) and on the Jetson with the D435i |
| **Navigation:** person following with a map and path planning | [`follow/`](follow/README.md) + [`sim_follow/`](follow/README.md#run-it) | tested in MuJoCo with a virtual D435i; ready to connect to the robot |

![The robot following its operator through a doorway](docs/images/follow_doorway.jpg)
*Following through a 1 m doorway in MuJoCo. Left: 3D view with the planned path (green), the
person as the robot sees them (purple) and obstacles it has mapped (red). Right: the robot's
camera, its depth image, and the robot's own map.*

---

## How it works

```
                    ┌──────────────────── VISION (Camera/) ────────────────────┐
 D435i color ─────► │ YOLO11n-pose ──► ByteTrack ──► gestures ──► operator lock │──► "start following"
                    │ (person + skeleton) (same ID)  (arms up…)   (one person)    │──► operator's box
                    └──────────────────────────────────────────────────────────┘
                    ┌────────────────── NAVIGATION (follow/) ──────────────────┐
 D435i depth ─────► │ obstacles ──► map around ──► A* / Dijkstra ──► path      │
 IMU tilt ────────► │ (floor and    the robot       to the person    follower  │──► (vx, wz) ──► walking
 odometry ────────► │  person       (forgets old                     + e-stop │               policy
                    │  removed)     obstacles)                                 │               (rl-gait)
                    └──────────────────────────────────────────────────────────┘
```

1. **The operator raises both arms.** The pose model sees the skeleton; after ~1 s the gesture
   counts and that person becomes the operator. Other people are ignored.
2. **Every camera frame (10 Hz)** the depth image is turned into obstacle points. The floor is
   removed by height, using the camera mount and the IMU tilt, and the operator is removed
   using their box.
3. **A 6 × 6 m map around the robot** remembers obstacles for 10 s, so it can still plan around
   things that have left the camera's view. Old obstacles fade, so errors in the odometry don't
   build up.
4. **A\*** (or Dijkstra: same path, slower) finds the shortest safe path to the person,
   re-planned every frame because the person keeps moving. Obstacles are grown by the robot's
   size plus a margin, and paths prefer to keep extra distance where there is room.
5. **The follower** steers along the path and keeps **~1.2 m** behind the person, never
   exceeding the speeds the walking policy was trained for. It stops if something is right in
   front of it, and searches when the person goes out of view.

| The operator raises both arms (robot still idle) | Going around a box |
|---|---|
| ![start](docs/images/follow_start.jpg) | ![box](docs/images/follow_box.jpg) |

---

## Try it

Set up the Python environment as described in the main [README](README.md) (MuJoCo,
Stable-Baselines3, OpenCV); the camera part also needs `pip install -r Camera/requirements.txt`.

**Navigation in simulation** (no camera needed):

```bash
python -m sim_follow.run_demo --scenario full                    # 4-panel window, video in logs/
mjpython -m sim_follow.run_demo --scenario full --viewer --no-video   # MuJoCo viewer + camera / depth / map windows (macOS)
python -m sim_follow.run_demo --scenario full --record follow.mp4     # HD video, real-time speed
python -m sim_follow.run_demo --all                              # every scenario, results table
```

Scenarios: `open`, `box`, `doorway`, `corner`, `vanish`, `full`. Add `--drift` for odometry
with errors, or `--method dijkstra` to use Dijkstra instead of A*.

**Vision** (on the Mac or on the Jetson):

```bash
cd Camera
python demo_video.py --video 0             # webcam: skeleton + gestures
sudo python demo_realsense.py              # D435i: color + measured depth (Jetson; macOS needs a self-built SDK)
```

**On the Jetson with the real D435i** (camera → YOLO + gestures → map → A* → walking command):

```bash
python follow_live.py --cam-height 0.75 --tilt 0                 # camera only, prints / shows the command
python -m sim.rl_deploy --dry-run --follow --model sim/models/command_ppo   # terminal 1: walking controller
python follow_live.py --cam-height 0.75 --tilt 0 --send          # terminal 2: sends (vx, vy, wz) to it
```

The follower talks to the controller over UDP on localhost (`follow/link.py`); if the camera program
stops, the controller drops to (0, 0, 0) after 0.5 s. The follower walks holonomically (forward,
sideways and turning, within the trained ranges); `--no-strafe` gives forward + turn only. Drop
`--dry-run` (and pass `--port`) only after the `TODO(hardware)` servo / IMU settings in
`sim/rl_deploy.py` are filled in and checked with the robot on a stand.

**Tests:**

```bash
python -m pytest follow -q                 # navigation (20 tests)
python -m pytest Camera/tests -q           # gestures (8 tests)
```

---

## Results in simulation

Every scenario was run twice: once with perfect odometry, and once with **drift** (8 % distance
error plus 0.01 rad/s gyro drift, pessimistic for the BNO055 IMU).

| Scenario | What it tests | Perfect odometry | With drift |
|---|---|---|---|
| open | open floor, person stops for 6 s | ✅ | ✅ |
| box | box between robot and person | ✅ | ✅ |
| doorway | 1 m doorway | ✅ | ✅ |
| corner | doorway, then round a wall out of sight | ✅ | ✅ |
| vanish | person leaves: search, then give up | ✅ | ✅ |
| full | all of the above in one course | ✅ | ✅ |

**12 / 12 passed.** In every run: no falls and no contact with any obstacle. The robot kept an
average of **1.28–1.40 m** to the person (target 1.2 m, never closer than 0.99 m). A* took
**11–22 ms** per plan on average on a MacBook Air.

![Corridor behind the wall](docs/images/follow_corridor.jpg)
*After the doorway the person turns into a corridor behind the wall. The map (bottom right)
shows both walls. The planned path is drawn in the robot's odometry frame, so it sits slightly
beside the robot where the odometry has drifted.*

---

## From simulation to the robot

Only the inputs change. `follow/` is plain Python + numpy and doesn't use MuJoCo:

| | Simulation | Robot |
|---|---|---|
| Camera | virtual D435i (424×240, 89°×58°, depth noise) | D435i |
| Operator | pixel mask from MuJoCo | YOLO11n-pose box from `Camera/` |
| Start | person holds both arms up | gesture code in `Camera/` |
| Odometry | simulated, optionally with drift | commanded speed + IMU yaw rate (or camera odometry) |
| Walking | trained policy in MuJoCo | `sim/rl_deploy.py` with the same policy |

**Before the first run on the robot:**

- **Camera mount:** set its real position and tilt (`CAM_POS`, `CAM_TILT_DEG` in
  `sim_follow/scene.py` and the `CameraModel` on the robot). Mounted low on the nose and
  tilted down, the camera sees only a nearby person's legs. That is fine for following, but
  gestures need the upper body: tilt the camera up or mount it higher, then check the floor
  blind zone again.
- **Speeds:** the walking policy is trained up to 0.2 m/s forward, so the operator has to walk
  slowly (~0.15 m/s in the tests).
- **Planning time on the Jetson:** a few plans took up to ~150 ms on the Mac. If the Jetson is
  much slower, plan at 5 Hz or use a coarser map (`map_res`).
- **First tests:** robot lifted or at reduced speed, with a hand on the emergency stop.

## Next steps

- **Option B:** run the real YOLO detector and gesture code on the simulated camera image
  (a textured person) instead of the MuJoCo mask.
- A ROS 2 node that publishes the operator's position and the command, and wiring the command
  into `sim/rl_deploy.py`.
- Visual odometry from the D435i if dead reckoning drifts too much on the real robot.

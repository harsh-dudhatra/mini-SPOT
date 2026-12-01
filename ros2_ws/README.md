# Mini-SPOT ROS 2 integration (micro-ROS)

The ESP32 runs micro-ROS firmware (`firmware/microros/`) with one ROS 2 node per part of the
robot: `leg_fr`, `leg_fl`, `leg_rr`, `leg_rl` (3 servos each) and `imu` (BNO055). A micro-ROS
agent on the Jetson relays their topics over USB serial at 921600 baud.

| Topic | Type | Node | Direction | Notes |
|---|---|---|---|---|
| `/leg_xx/joint_commands` | `std_msgs/Float64MultiArray` | `leg_xx` subscribes | Jetson → ESP32 | 3 angles in rad (sim angles): hip, thigh, calf |
| `/leg_xx/joint_states` | `sensor_msgs/JointState` | `leg_xx` publishes | ESP32 → Jetson | commanded angles (servos have no feedback), 50 Hz |
| `/imu/data` | `sensor_msgs/Imu` | `imu` publishes | ESP32 → Jetson | BNO055 quaternion, gyro rad/s, accel m/s², 50 Hz |
| `/spot/status` | `std_msgs/String` | all 5 publish | ESP32 → Jetson | errors such as "FR_thigh_joint out of limit" |

`xx` = `fr`, `fl`, `rr`, `rl`. Servos switch on only while all 4 legs receive commands, and all
switch off when any leg gets none for 300 ms (one output-enable pin on the PCA9685).

## Moving one servo at a time (`joint_controller`)

`joint_controller` runs on the Jetson and gives each of the 12 servos its own topic,
`/joint/<name>` (`std_msgs/Float64`, rad), e.g. `/joint/FR_thigh_joint`. It keeps a target for
all 12 joints and streams all 4 legs at 50 Hz, so changing one joint leaves the other 11 where
they are. It sends nothing until the first `/joint/...` message, starts from the angles in
`/leg_xx/joint_states`, moves at most `max_speed` (default 1.0 rad/s), and rejects values
outside `MIN_US`..`MAX_US`. Ctrl+C stops it; the servos switch off ~300 ms later.

```bash
ros2 launch mini_spot_ros robot.launch.py agent:=fake test:=joints     # no robot needed
ros2 topic pub --once /joint/FR_thigh_joint std_msgs/msg/Float64 "{data: 0.8}"
ros2 topic echo /leg_fr/joint_states
```

| Path | Contents |
|---|---|
| `firmware/microros/main.cpp` | micro-ROS firmware, PlatformIO env `microros` |
| `firmware/microros/mini_spot.meta` | micro-ROS library size settings (5 nodes) |
| `firmware/microros/check_sync.py` | checks calibration values match `firmware/src/main.cpp` |
| `jetson/setup_ros2.sh` | ROS 2 (Jazzy on Ubuntu 24.04) + micro-ROS agent setup for the Jetson Orin Nano |
| `ros2_ws/src/mini_spot_ros` | test nodes (`home_pose`, `walk_test`, `joint_controller`, `bringup_check`, `fake_esp32`) and `robot.launch.py` |

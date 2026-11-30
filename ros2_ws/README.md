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

| Path | Contents |
|---|---|
| `firmware/microros/main.cpp` | micro-ROS firmware, PlatformIO env `microros` |
| `firmware/microros/mini_spot.meta` | micro-ROS library size settings (5 nodes) |
| `firmware/microros/check_sync.py` | checks calibration values match `firmware/src/main.cpp` |
| `jetson/setup_ros2.sh` | ROS 2 (Jazzy on Ubuntu 24.04) + micro-ROS agent setup for the Jetson Orin Nano |
| `ros2_ws/src/mini_spot_ros` | test nodes (`home_pose`, `walk_test`, `bringup_check`, `fake_esp32`) and `robot.launch.py` |

// micro-ROS firmware for Mini-SPOT (ESP32 DevKit, PlatformIO env: microros)
//
// The ESP32 runs 5 ROS 2 nodes, one per part of the robot:
//   leg_fr, leg_fl, leg_rr, leg_rl   3 servos each (hip, thigh, calf)
//   imu                              BNO055
// It needs the micro-ROS agent running on the Jetson/laptop, e.g. (one line):
//   docker run -it --rm --net=host -v /dev:/dev -v /dev/shm:/dev/shm --privileged
//     microros/micro-ros-agent:jazzy serial --dev /dev/mini-spot -b 921600
// 5 nodes need a bigger micro-ROS library config: microros/mini_spot.meta
//
// Topics (xx = fr, fl, rr, rl)
//   leg_xx  sub  /leg_xx/joint_commands  std_msgs/Float64MultiArray  3 angles in rad (sim/MJCF angles)
//                                        order: shoulder(hip), thigh, calf
//   leg_xx  pub  /leg_xx/joint_states    sensor_msgs/JointState      commanded angles (servos have no feedback)
//   imu     pub  /imu/data               sensor_msgs/Imu             BNO055 quaternion, gyro rad/s, accel m/s^2
//   all     pub  /spot/status            std_msgs/String             errors, e.g. a joint out of limit
//
// Safety logic is the same as src/main.cpp, per leg: the 3 values of a leg are
// checked before that leg moves, max 100 us step per command.
// Safety stays GLOBAL: the PCA9685 has one OE pin for all servos. Servos switch
// on only when all 4 legs get commands, and all switch off when any leg has had
// no command for WATCHDOG_MS, or the agent is lost.
//
// NOTE: Serial carries micro-ROS bytes now. Do NOT use Serial.print here,
// it breaks the link. Use /spot/status or a second UART for debugging.

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <Adafruit_BNO055.h>
#include <micro_ros_platformio.h>

#include <rcl/rcl.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <rmw_microros/rmw_microros.h>

#include <std_msgs/msg/float64_multi_array.h>
#include <std_msgs/msg/string.h>
#include <sensor_msgs/msg/joint_state.h>
#include <sensor_msgs/msg/imu.h>

#include "board_pins.h"

// ---------------------------------------------------------------- settings
const long BAUD = 921600;            // must match the agent's -b; 115200 is too slow for 5 nodes at 50 Hz
const unsigned long PERIOD_MS = 20;  // 50 Hz: IMU + joint_states
const unsigned long WATCHDOG_MS = 300; // no command this long -> servos off

const int NUM_SERVOS = 12;
const int NUM_LEGS = 4;
const int JOINTS_PER_LEG = 3;
const char* LEG[NUM_LEGS] = {"leg_fr", "leg_fl", "leg_rr", "leg_rl"};  // node names
const int CHANNEL[NUM_SERVOS] = { 0,  1,  2,   // FR
                                  4,  5,  6,   // FL
                                  8,  9, 10,   // RR
                                 12, 13, 14};  // RL
const char* NAME[NUM_SERVOS] = {"FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
                                "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
                                "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
                                "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"};

// copied from src/main.cpp (commit 45195f6), keep both in sync
const int HOME_US[NUM_SERVOS] = {1525, 1150, 1500,  1650, 1700, 1500,
                                 1600, 1225, 1500,  1500, 1700, 1500};
const int MIN_US[NUM_SERVOS]  = {1195,  740,  970,  1050, 1100, 1150,
                                 1130, 1125, 1400,   520, 1200, 1110};
const int MAX_US[NUM_SERVOS]  = {1975, 1840, 1870,  2550, 1950, 2130,
                                 2510, 1325, 1600,  1970, 2290, 1990};
const int MAX_STEP = 100;

// copied from serial-parser/serialParser.py
// sim pose that matches HOME_US, per leg: shoulder, thigh, calf
const double SIM_HOME[NUM_SERVOS] = {0.0, 0.687, -1.0,  0.0, 0.687, -1.0,
                                     0.0, 0.687, -1.0,  0.0, 0.687, -1.0};
const int SIGN[NUM_SERVOS] = {+1, -1, -1,  +1, +1, +1,
                              +1, -1, -1,  +1, +1, +1};
// UNVERIFIED: assumes 180 deg servo, 500..2500 us. Measure before trusting angles.
const double US_PER_RAD = 2000.0 / PI;

// ---------------------------------------------------------------- hardware
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();
Adafruit_BNO055 bno = Adafruit_BNO055(55, 0x28, &Wire);
bool imuOk = false;
bool pwmOk = false;

int pulse[NUM_SERVOS];
bool outputsOn = false;
unsigned long lastCommand[NUM_LEGS] = {0, 0, 0, 0};
bool legCommanded[NUM_LEGS] = {false, false, false, false};

// true when every leg got a command within WATCHDOG_MS
bool allLegsFresh(unsigned long now) {
  for (int leg = 0; leg < NUM_LEGS; leg++) {
    if (!legCommanded[leg] || now - lastCommand[leg] > WATCHDOG_MS) return false;
  }
  return true;
}

void setOutputs(bool on) {
  digitalWrite(PCA_OE_PIN, on ? LOW : HIGH);
  outputsOn = on;
}

void setPulse(int i, int us) {
  pulse[i] = constrain(us, MIN_US[i], MAX_US[i]);
  pwm.writeMicroseconds(CHANNEL[i], pulse[i]);
}

int angleToPulse(int i, double rad) {
  return HOME_US[i] + (int)lround(SIGN[i] * (rad - SIM_HOME[i]) * US_PER_RAD);
}

double pulseToAngle(int i, int us) {
  return SIM_HOME[i] + SIGN[i] * (us - HOME_US[i]) / US_PER_RAD;
}

// ---------------------------------------------------------------- micro-ROS
rcl_allocator_t allocator;
rclc_support_t support;
rcl_node_t legNode[NUM_LEGS];
rcl_node_t imuNode;
rcl_subscription_t cmdSub[NUM_LEGS];
rcl_publisher_t jointPub[NUM_LEGS], legStatusPub[NUM_LEGS];
rcl_publisher_t imuPub, imuStatusPub;
rcl_timer_t timer;
rclc_executor_t executor;

char cmdTopic[NUM_LEGS][32];    // "leg_fr/joint_commands"
char stateTopic[NUM_LEGS][32];  // "leg_fr/joint_states"

std_msgs__msg__Float64MultiArray cmdMsg[NUM_LEGS];
double cmdBuffer[NUM_LEGS][JOINTS_PER_LEG];

sensor_msgs__msg__JointState jointMsg[NUM_LEGS];
rosidl_runtime_c__String jointNames[NUM_SERVOS];
double jointPos[NUM_SERVOS];

sensor_msgs__msg__Imu imuMsg;
char imuFrame[] = "imu_link";

std_msgs__msg__String statusMsg;
char statusBuffer[96];

enum State { WAITING_AGENT, AGENT_AVAILABLE, AGENT_CONNECTED, AGENT_DISCONNECTED };
State state = WAITING_AGENT;

// each node has its own /spot/status publisher, so `ros2 topic info` shows who reported
void publishStatus(rcl_publisher_t* pub, const char* text) {
  if (state != AGENT_CONNECTED) return;
  strncpy(statusBuffer, text, sizeof(statusBuffer) - 1);
  statusBuffer[sizeof(statusBuffer) - 1] = '\0';
  statusMsg.data.size = strlen(statusBuffer);
  rcl_ret_t rc = rcl_publish(pub, &statusMsg, NULL);
  (void)rc;
}

void stamp(builtin_interfaces__msg__Time& t) {
  int64_t ns = rmw_uros_epoch_nanos();  // synced with the agent in createEntities()
  t.sec = (int32_t)(ns / 1000000000LL);
  t.nanosec = (uint32_t)(ns % 1000000000LL);
}

// /leg_xx/joint_commands: same checks as readUsFromCommand() in src/main.cpp, for one leg
void legCommand(int leg, const void* msgin) {
  const std_msgs__msg__Float64MultiArray* msg = (const std_msgs__msg__Float64MultiArray*)msgin;
  char text[96];
  if (msg->data.size != JOINTS_PER_LEG) {
    snprintf(text, sizeof(text), "Err: %s needs 3 values (hip, thigh, calf)", LEG[leg]);
    publishStatus(&legStatusPub[leg], text);
    return;
  }
  int first = leg * JOINTS_PER_LEG;
  int target[JOINTS_PER_LEG];
  for (int j = 0; j < JOINTS_PER_LEG; j++) {
    int i = first + j;
    target[j] = angleToPulse(i, msg->data.data[j]);
    if (target[j] < MIN_US[i] || target[j] > MAX_US[i]) {
      snprintf(text, sizeof(text), "Err: %s out of limit (%d us, allowed %d-%d)",
               NAME[i], target[j], MIN_US[i], MAX_US[i]);
      publishStatus(&legStatusPub[leg], text);
      return;  // this leg does not move if one of its values is bad
    }
  }
  for (int j = 0; j < JOINTS_PER_LEG; j++) {
    int i = first + j;
    int step = constrain(target[j] - pulse[i], -MAX_STEP, MAX_STEP);
    setPulse(i, pulse[i] + step);
  }
  unsigned long now = millis();
  lastCommand[leg] = now;
  legCommanded[leg] = true;
  // one OE pin for all servos: switch on only when all 4 legs are being commanded
  if (!outputsOn && pwmOk && allLegsFresh(now)) setOutputs(true);
}

// rclc callbacks get only the message, so one small wrapper per leg
void cmdFR(const void* m) { legCommand(0, m); }
void cmdFL(const void* m) { legCommand(1, m); }
void cmdRR(const void* m) { legCommand(2, m); }
void cmdRL(const void* m) { legCommand(3, m); }
rclc_subscription_callback_t LEG_CALLBACK[NUM_LEGS] = {cmdFR, cmdFL, cmdRR, cmdRL};

void timerCallback(rcl_timer_t* t, int64_t lastCallTime) {
  (void)lastCallTime;
  if (t == NULL) return;

  for (int i = 0; i < NUM_SERVOS; i++) jointPos[i] = pulseToAngle(i, pulse[i]);
  rcl_ret_t rc;
  for (int leg = 0; leg < NUM_LEGS; leg++) {
    stamp(jointMsg[leg].header.stamp);
    rc = rcl_publish(&jointPub[leg], &jointMsg[leg], NULL);
  }
  (void)rc;

  if (imuOk) {
    imu::Quaternion q = bno.getQuat();
    imu::Vector<3> w = bno.getVector(Adafruit_BNO055::VECTOR_GYROSCOPE);     // deg/s
    imu::Vector<3> a = bno.getVector(Adafruit_BNO055::VECTOR_ACCELEROMETER); // m/s^2
    stamp(imuMsg.header.stamp);
    imuMsg.orientation.w = q.w();
    imuMsg.orientation.x = q.x();
    imuMsg.orientation.y = q.y();
    imuMsg.orientation.z = q.z();
    imuMsg.angular_velocity.x = w.x() * DEG_TO_RAD;
    imuMsg.angular_velocity.y = w.y() * DEG_TO_RAD;
    imuMsg.angular_velocity.z = w.z() * DEG_TO_RAD;
    imuMsg.linear_acceleration.x = a.x();
    imuMsg.linear_acceleration.y = a.y();
    imuMsg.linear_acceleration.z = a.z();
    rc = rcl_publish(&imuPub, &imuMsg, NULL);
    (void)rc;
  }
}

void initMessages() {
  for (int i = 0; i < NUM_SERVOS; i++) {
    jointNames[i].data = (char*)NAME[i];
    jointNames[i].size = strlen(NAME[i]);
    jointNames[i].capacity = jointNames[i].size + 1;
  }
  for (int leg = 0; leg < NUM_LEGS; leg++) {
    snprintf(cmdTopic[leg], sizeof(cmdTopic[leg]), "%s/joint_commands", LEG[leg]);
    snprintf(stateTopic[leg], sizeof(stateTopic[leg]), "%s/joint_states", LEG[leg]);

    // command buffer: room for exactly 3 doubles, no layout dims
    std_msgs__msg__Float64MultiArray__init(&cmdMsg[leg]);
    cmdMsg[leg].data.data = cmdBuffer[leg];
    cmdMsg[leg].data.size = 0;
    cmdMsg[leg].data.capacity = JOINTS_PER_LEG;

    // joint_states of this leg point into the shared 12-joint arrays
    int first = leg * JOINTS_PER_LEG;
    sensor_msgs__msg__JointState__init(&jointMsg[leg]);
    jointMsg[leg].name.data = &jointNames[first];
    jointMsg[leg].name.size = JOINTS_PER_LEG;
    jointMsg[leg].name.capacity = JOINTS_PER_LEG;
    jointMsg[leg].position.data = &jointPos[first];
    jointMsg[leg].position.size = JOINTS_PER_LEG;
    jointMsg[leg].position.capacity = JOINTS_PER_LEG;
  }

  sensor_msgs__msg__Imu__init(&imuMsg);
  imuMsg.header.frame_id.data = imuFrame;
  imuMsg.header.frame_id.size = strlen(imuFrame);
  imuMsg.header.frame_id.capacity = sizeof(imuFrame);
  // covariances stay 0 = "unknown" (ROS convention)

  std_msgs__msg__String__init(&statusMsg);
  statusMsg.data.data = statusBuffer;
  statusMsg.data.size = 0;
  statusMsg.data.capacity = sizeof(statusBuffer);
}

bool createEntities() {
  allocator = rcl_get_default_allocator();
  if (rclc_support_init(&support, 0, NULL, &allocator) != RCL_RET_OK) return false;
  // best effort for the 50 Hz streams: a lost message is replaced 20 ms later
  // reliable for errors: rare, and should not get lost
  for (int leg = 0; leg < NUM_LEGS; leg++) {
    if (rclc_node_init_default(&legNode[leg], LEG[leg], "", &support) != RCL_RET_OK) return false;
    if (rclc_subscription_init_best_effort(&cmdSub[leg], &legNode[leg],
          ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float64MultiArray), cmdTopic[leg]) != RCL_RET_OK) return false;
    if (rclc_publisher_init_best_effort(&jointPub[leg], &legNode[leg],
          ROSIDL_GET_MSG_TYPE_SUPPORT(sensor_msgs, msg, JointState), stateTopic[leg]) != RCL_RET_OK) return false;
    if (rclc_publisher_init_default(&legStatusPub[leg], &legNode[leg],
          ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, String), "spot/status") != RCL_RET_OK) return false;
  }
  if (rclc_node_init_default(&imuNode, "imu", "", &support) != RCL_RET_OK) return false;
  if (rclc_publisher_init_best_effort(&imuPub, &imuNode,
        ROSIDL_GET_MSG_TYPE_SUPPORT(sensor_msgs, msg, Imu), "imu/data") != RCL_RET_OK) return false;
  if (rclc_publisher_init_default(&imuStatusPub, &imuNode,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, String), "spot/status") != RCL_RET_OK) return false;

#ifdef MICRO_ROS_DISTRO_HUMBLE
  if (rclc_timer_init_default(&timer, &support, RCL_MS_TO_NS(PERIOD_MS), timerCallback) != RCL_RET_OK) return false;
#else  // jazzy and newer: old call is deprecated
  if (rclc_timer_init_default2(&timer, &support, RCL_MS_TO_NS(PERIOD_MS), timerCallback, true) != RCL_RET_OK) return false;
#endif

  // handles: 4 leg subscriptions + 1 timer
  executor = rclc_executor_get_zero_initialized_executor();
  if (rclc_executor_init(&executor, &support.context, NUM_LEGS + 1, &allocator) != RCL_RET_OK) return false;
  for (int leg = 0; leg < NUM_LEGS; leg++) {
    if (rclc_executor_add_subscription(&executor, &cmdSub[leg], &cmdMsg[leg],
          LEG_CALLBACK[leg], ON_NEW_DATA) != RCL_RET_OK) return false;
  }
  if (rclc_executor_add_timer(&executor, &timer) != RCL_RET_OK) return false;

  rmw_uros_sync_session(100);  // so rmw_uros_epoch_nanos() gives the host's time
  return true;
}

void destroyEntities() {
  rmw_context_t* rmwContext = rcl_context_get_rmw_context(&support.context);
  (void)rmw_uros_set_context_entity_destroy_session_timeout(rmwContext, 0);

  rcl_ret_t rc;
  for (int leg = 0; leg < NUM_LEGS; leg++) {
    rc = rcl_subscription_fini(&cmdSub[leg], &legNode[leg]);
    rc = rcl_publisher_fini(&jointPub[leg], &legNode[leg]);
    rc = rcl_publisher_fini(&legStatusPub[leg], &legNode[leg]);
  }
  rc = rcl_publisher_fini(&imuPub, &imuNode);
  rc = rcl_publisher_fini(&imuStatusPub, &imuNode);
  rc = rcl_timer_fini(&timer);
  rclc_executor_fini(&executor);
  for (int leg = 0; leg < NUM_LEGS; leg++) rc = rcl_node_fini(&legNode[leg]);
  rc = rcl_node_fini(&imuNode);
  rclc_support_fini(&support);
  (void)rc;
}

// ---------------------------------------------------------------- setup/loop
void setup() {
  pinMode(PCA_OE_PIN, OUTPUT);
  setOutputs(false);  // servos off until the first good command

  Serial.begin(BAUD);
  set_microros_serial_transports(Serial);

  Wire.begin(SDA_PIN, SCL_PIN);
  imuOk = bno.begin(OPERATION_MODE_IMUPLUS);
  if (imuOk) bno.setExtCrystalUse(true);

  pwmOk = pwm.begin();
  if (pwmOk) {
    pwm.setOscillatorFrequency(25000000);
    pwm.setPWMFreq(50);
    delay(10);
    for (int i = 0; i < NUM_SERVOS; i++) setPulse(i, HOME_US[i]);
  } else {
    for (int i = 0; i < NUM_SERVOS; i++) pulse[i] = HOME_US[i];
  }

  initMessages();
}

void loop() {
  static unsigned long lastPing = 0;
  unsigned long now = millis();

  // watchdog runs in every state: one leg without commands -> all servos off
  if (outputsOn && !allLegsFresh(now)) setOutputs(false);

  switch (state) {
    case WAITING_AGENT:
      if (now - lastPing > 500) {
        lastPing = now;
        if (rmw_uros_ping_agent(100, 1) == RMW_RET_OK) state = AGENT_AVAILABLE;
      }
      break;

    case AGENT_AVAILABLE:
      if (createEntities()) {
        state = AGENT_CONNECTED;
        if (!imuOk) publishStatus(&imuStatusPub, "Err: BNO055 not found, no IMU data");
        if (!pwmOk) publishStatus(&legStatusPub[0], "Err: Servo Driver not found");
      } else {
        destroyEntities();
        state = WAITING_AGENT;
      }
      break;

    case AGENT_CONNECTED:
      if (now - lastPing > 1000) {
        lastPing = now;
        if (rmw_uros_ping_agent(100, 1) != RMW_RET_OK) {
          state = AGENT_DISCONNECTED;
          break;
        }
      }
      rclc_executor_spin_some(&executor, RCL_MS_TO_NS(5));
      break;

    case AGENT_DISCONNECTED:
      setOutputs(false);  // lost the host: servos limp
      destroyEntities();
      state = WAITING_AGENT;
      break;
  }
}

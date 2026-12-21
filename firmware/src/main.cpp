#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <Adafruit_BNO055.h>
#include "board_pins.h"

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();
Adafruit_BNO055 bno = Adafruit_BNO055(55, 0x28, &Wire);

const unsigned long IMU_MS = 20; // 50 Hz, same as the control rate
unsigned long lastImu = 0;       // millis() of the last IMU line
bool imuOk = false;              // false -> no IMU lines, servos still work

const int NUM_SERVOS = 12; // total 12 servos
// order per leg: shoulder, thigh, calf

const int CHANNEL[NUM_SERVOS] = { 0,  1,  2,   // FR
                                  4,  5,  6,   // FL
                                  8,  9, 10,   // RR
                                 12, 13, 14};  // RL
const char* NAME[NUM_SERVOS] = {"FR_shoulder", "FR_thigh", "FR_calf",
                                "FL_shoulder", "FL_thigh", "FL_calf",
                                "RR_shoulder", "RR_thigh", "RR_calf",
                                "RL_shoulder", "RL_thigh", "RL_calf",};

// home pulses, checked on the robot, same order as CHANNEL
const int HOME_US[NUM_SERVOS] = {1525, 1150, 1500,   // FR
                                 1650, 1700, 1500,   // FL
                                 1600, 1225, 1500,   // RR
                                 1500, 1700, 1500};  // RL

const int MIN_US[NUM_SERVOS] = {1175,  630,  950,   // FR  measured 1145,  690,  920
                                1300, 820, 1000,   // FL  measured 1000, 1050, 1100
                                1250, 765, 1050,   // RR
                                1150, 890, 1100};  // RL  measured  470, 1150, 1060
const int MAX_US[NUM_SERVOS] = {1875, 2210, 1850,   // FR  measured 2025, 1890, 1920
                                2000, 2160, 2000,   // FL  measured 2600, 2000, 2180
                                1950, 1955, 1950,   // RR
                                1850, 2190, 2000};  // RL  measured 2020, 2340, 2040

const int MAX_STEP = 50; // max step at a time, not letting servo jump

// no good command for this long -> servos off (jetson crashed, cable out)
const unsigned long WATCHDOG_MS = 200;
// the servos are digital and hold position without pulses, so OE can't make them limp:
// on a timeout, walk them back to home instead (MAX_STEP every 20 ms)
const unsigned long HOME_STEP_MS = 20;
unsigned long lastHomeStep = 0; // millis() of the last step toward home
bool watchdogFired = false;     // true -> "going home" already printed

int pulse[NUM_SERVOS];    // pulse each servo has right now
int newPulse[NUM_SERVOS]; // pulse asked for in the last command
char line[100];
unsigned long lastCommand = 0; // millis() of the last good command
bool outputsOn = false;        // OE LOW right now?


bool readUsFromCommand() {
  int len = Serial.readBytesUntil('\n', line, sizeof(line) - 1);
  line[len] = '\0';

  int count = 0;
  char* token = strtok(line, ", \r");
  while(token != NULL && count < NUM_SERVOS) {
    newPulse[count] = atoi(token);
    count++;
    token = strtok(NULL, ", \r");
  }

  if (count != NUM_SERVOS) {
    Serial.println("Err: need 12 values.");
    return false;
  }

  // check all values first, so a bad one doesn't leave half the servos moved
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (newPulse[i] < MIN_US[i] || newPulse[i] > MAX_US[i]) {
      Serial.print("Err: ");
      Serial.print(NAME[i]);
      Serial.print(" out of limit ");
      Serial.print(MIN_US[i]);
      Serial.print("-");
      Serial.println(MAX_US[i]);
      return false;
    }
  }
  return true;
}

// clamp to limits, write to the servo
void setPulse(int i, int us) {
  pulse[i] = constrain(us, MIN_US[i], MAX_US[i]);
  pwm.writeMicroseconds(CHANNEL[i], pulse[i]);
}

// move every servo toward target, at most MAX_STEP per call
void stepToward(const int target[]) {
  for (int i = 0; i < NUM_SERVOS; i++) {
    int step = target[i] - pulse[i];
    if (step > MAX_STEP) step = MAX_STEP;     // too far up, only go MAX_STEP
    if (step < -MAX_STEP) step = -MAX_STEP;   // too far down, same
    setPulse(i, pulse[i] + step);
  }
}

// all servos on/off with the PCA9685 OE pin (LOW = on)
void setOutputs(bool on) {
  if (on) digitalWrite(PCA_OE_PIN, LOW);
  else digitalWrite(PCA_OE_PIN, HIGH);
  outputsOn = on;
}

// one short line for all servos, so it stays fast when the jetson sends often
void printPulses() {
  Serial.print("OK");
  for (int i = 0; i < NUM_SERVOS; i++) {
    Serial.print(" ");
    Serial.print(pulse[i]);
  }
  Serial.println();
}

// I,gx,gy,gz,wx,wy,wz,ax,ay,az
void printImu() {
  imu::Vector<3> g = bno.getVector(Adafruit_BNO055::VECTOR_GRAVITY);     // m/s^2
  imu::Vector<3> w = bno.getVector(Adafruit_BNO055::VECTOR_GYROSCOPE);   // deg/s
  imu::Vector<3> a = bno.getVector(Adafruit_BNO055::VECTOR_LINEARACCEL); // m/s^2, gravity removed
  Serial.print("I,");
  Serial.print(g.x(), 2); Serial.print(",");
  Serial.print(g.y(), 2); Serial.print(",");
  Serial.print(g.z(), 2); Serial.print(",");
  Serial.print(w.x(), 2); Serial.print(",");
  Serial.print(w.y(), 2); Serial.print(",");
  Serial.print(w.z(), 2); Serial.print(",");
  Serial.print(a.x(), 2); Serial.print(",");
  Serial.print(a.y(), 2); Serial.print(",");
  Serial.println(a.z(), 2);
}

void setup() {
  pinMode(PCA_OE_PIN, OUTPUT);
  setOutputs(false); // servos off until everything is set up
  Serial.begin(115200);
  Serial.setTimeout(50); // don't wait 1s for a broken line
  Wire.begin(SDA_PIN, SCL_PIN); // must come before pwm.begin()

  // IMUPLUS = accel + gyro only, no magnetometer (servo magnets would mess it up)
  imuOk = bno.begin(OPERATION_MODE_IMUPLUS);
  if (imuOk) bno.setExtCrystalUse(true); // breakout has a 32 kHz crystal
  else Serial.println("Err: BNO055 not found, no IMU data");

  if (!pwm.begin()) {
    Serial.println("Err: Servo Driver not found");
    return; // stop setup here, OE stays HIGH, servos stay off
  }
  pwm.setOscillatorFrequency(25000000); // 25MHz
  pwm.setPWMFreq(50);
  // 400 kHz instead of 100 kHz: 12 servo writes took ~27 ms, longer than the 20 ms cycle
  // set after bno.begin() and pwm.begin(), they restart Wire
  Wire.setClock(400000);
  delay(10);

  // no step limit here, we don't know where the servos are at startup
  for (int i = 0; i < NUM_SERVOS; i++) setPulse(i, HOME_US[i]);
  delay(100);
  setOutputs(true);
  lastCommand = millis(); // watchdog starts counting now
  printPulses();
}

void loop() {
  // watchdog: no good command for too long, walk back to home
  if (WATCHDOG_MS > 0 && millis() - lastCommand > WATCHDOG_MS) {
    if (!watchdogFired) {
      Serial.println("Err: no command, going home");
      watchdogFired = true;
    }
    if (millis() - lastHomeStep >= HOME_STEP_MS) {
      lastHomeStep = millis();
      stepToward(HOME_US);
    }
  }

  if (imuOk && millis() - lastImu >= IMU_MS) {
    lastImu = millis();
    printImu();
  }

  if (!Serial.available()) return;
  if (!readUsFromCommand()) return;

  stepToward(newPulse);
  lastCommand = millis();
  watchdogFired = false; // commands are back, print again on the next timeout
  printPulses();
}

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_BNO055.h>

// IMU-only test: BNO055 on the ESP32 DevKit, nothing else
const int SDA_PIN = 21; // default I2C data pin on the DevKit
const int SCL_PIN = 22; // default I2C clock pin on the DevKit

// address 0x28 if ADR pin is LOW, 0x29 if HIGH -> try the other one if begin() fails
Adafruit_BNO055 bno = Adafruit_BNO055(55, 0x28, &Wire);

const unsigned long PRINT_MS = 100; // 10 Hz, easy to read in the monitor
unsigned long lastPrint = 0;        // millis() of the last print

void setup() {
  Serial.begin(115200);
  delay(500); // give the monitor time to connect
  Serial.println("hd-testing: IMU test");
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(50000); // 50 kHz: BNO055 clock-stretches, the ESP32 copes better when slow
  delay(1000);          // BNO055 needs ~650 ms after power-on before it answers

  // IMUPLUS = accel + gyro only, no magnetometer (servo magnets would mess it up)
  if (!bno.begin(OPERATION_MODE_IMUPLUS)) {
    Serial.println("Err: BNO055 not found, check wiring / address");
    while (true) delay(1000); // nothing to do without the IMU
  }
  bno.setExtCrystalUse(true); // breakout has a 32 kHz crystal, more stable
  delay(100);
  Serial.println("BNO055 found");
}

void loop() {
  if (millis() - lastPrint < PRINT_MS) return;
  lastPrint = millis();

  // x = heading, y = roll, z = pitch, all in degrees
  imu::Vector<3> euler = bno.getVector(Adafruit_BNO055::VECTOR_EULER);
  imu::Vector<3> g = bno.getVector(Adafruit_BNO055::VECTOR_GRAVITY);   // m/s^2
  imu::Vector<3> w = bno.getVector(Adafruit_BNO055::VECTOR_GYROSCOPE); // deg/s

  // 0 = not calibrated, 3 = fully calibrated
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);

  Serial.printf("roll %6.1f pitch %6.1f yaw %6.1f | g %5.2f %5.2f %5.2f | w %6.1f %6.1f %6.1f | cal %d/%d/%d\n",
                euler.y(), euler.z(), euler.x(),
                g.x(), g.y(), g.z(),
                w.x(), w.y(), w.z(),
                sys, gyro, accel);
}

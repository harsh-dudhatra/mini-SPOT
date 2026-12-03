#include <Arduino.h>
#include <Wire.h>

// MPU6050 test with plain Wire, no library
// (cheap "ITG/MPU" boards are often clones that fail a library's ID check)
const int SDA_PIN = 21; // default I2C data pin on the DevKit
const int SCL_PIN = 22; // default I2C clock pin on the DevKit

const uint8_t MPU_ADDR = 0x68; // 0x68 if AD0 is LOW/open, 0x69 if HIGH

// registers, from the MPU6050 register map
const uint8_t REG_PWR_MGMT_1 = 0x6B; // write 0 to wake it up (it starts asleep)
const uint8_t REG_ACCEL_X    = 0x3B; // first of 14 data bytes: accel xyz, temp, gyro xyz
const uint8_t REG_WHO_AM_I   = 0x75; // 0x68 on a real MPU6050, clones give other values

// default ranges: +-2 g and +-250 deg/s
const float ACCEL_LSB_PER_G   = 16384.0;
const float GYRO_LSB_PER_DEGS = 131.0;

const unsigned long PRINT_MS = 100; // 10 Hz, easy to read in the monitor
unsigned long lastPrint = 0;        // millis() of the last print

void writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

// two bytes, high byte first, as a signed number
int16_t read16() {
  int16_t high = Wire.read();
  int16_t low = Wire.read();
  return (high << 8) | low;
}

void setup() {
  Serial.begin(115200);
  delay(500); // give the monitor time to connect
  Serial.println("hd-testing: MPU6050 test");
  Wire.begin(SDA_PIN, SCL_PIN);

  // is anything answering at MPU_ADDR?
  Wire.beginTransmission(MPU_ADDR);
  if (Wire.endTransmission() != 0) {
    Serial.println("Err: MPU6050 not found, check wiring / address");
    while (true) delay(1000); // nothing to do without the IMU
  }

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(REG_WHO_AM_I);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  Serial.printf("WHO_AM_I = 0x%02X (0x68 = real MPU6050)\n", Wire.read());

  writeReg(REG_PWR_MGMT_1, 0); // wake up
  delay(100);
}

void loop() {
  if (millis() - lastPrint < PRINT_MS) return;
  lastPrint = millis();

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(REG_ACCEL_X);
  Wire.endTransmission(false); // false = keep the bus for the read
  Wire.requestFrom(MPU_ADDR, (uint8_t)14);

  float ax = read16() / ACCEL_LSB_PER_G * 9.81; // m/s^2
  float ay = read16() / ACCEL_LSB_PER_G * 9.81;
  float az = read16() / ACCEL_LSB_PER_G * 9.81;
  float temp = read16() / 340.0 + 36.53;        // deg C, formula from the datasheet
  float gx = read16() / GYRO_LSB_PER_DEGS;      // deg/s
  float gy = read16() / GYRO_LSB_PER_DEGS;
  float gz = read16() / GYRO_LSB_PER_DEGS;

  // tilt from gravity only (noisy when moving, fine when still)
  float roll  = atan2(ay, az) * 180.0 / PI;
  float pitch = atan2(-ax, sqrt(ay * ay + az * az)) * 180.0 / PI;

  Serial.printf("roll %6.1f pitch %6.1f | a %5.2f %5.2f %5.2f | w %6.1f %6.1f %6.1f | %4.1f C\n",
                roll, pitch, ax, ay, az, gx, gy, gz, temp);
}

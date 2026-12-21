#include <Arduino.h>
#include <Wire.h>

// lists every I2C address that answers, once a second
// expected: 0x28 (BNO055, 0x29 if ADR is HIGH), 0x68 (MPU6050), 0x40 + 0x70 (PCA9685)
const int SDA_PIN = 21; // default I2C data pin on the DevKit
const int SCL_PIN = 22; // default I2C clock pin on the DevKit

void setup() {
  Serial.begin(115200);
  delay(500); // give the monitor time to connect
  Serial.println("hd-testing: I2C scan");
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(50000); // slow, same as the BNO055 test
}

void loop() {
  int found = 0;
  Serial.print("found:");

  // 0x01..0x7F, 0x00 is the general call address
  for (uint8_t addr = 1; addr < 128; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) { // 0 = device sent ACK
      Serial.printf(" 0x%02X", addr);
      found++;
    }
  }

  if (found == 0) Serial.print(" nothing, check SDA/SCL/GND/power/solder joints");
  Serial.println();
  delay(1000);
}

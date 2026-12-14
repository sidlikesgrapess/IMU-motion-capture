// mpu6050.h -- register-level MPU6050 driver (and MPU6500-compatible clones) over Arduino Wire.
// Configuration per SPEC 2: PLL clock (gyro X), accel +-16 g, gyro +-2000 dps, DLPF_CFG=1,
// SMPLRT_DIV=1 -> 500 Hz, FIFO with accel+gyro (12 B/sample), data-ready INT pulse on GPIO19.
#pragma once

#include <Wire.h>

#include "imu.h"

class Mpu6050 : public IImu {
 public:
  static constexpr int PIN_SDA = 21;
  static constexpr int PIN_SCL = 22;
  static constexpr int PIN_INT = 19;
  static constexpr uint32_t I2C_HZ = 400000;
  static constexpr uint8_t ADDR = 0x68;

  explicit Mpu6050(TwoWire& wire = Wire) : wire_(wire) {}

  bool begin() override;
  uint8_t whoAmI() const override { return who_; }
  const char* name() const override;
  FifoStatus readFifo(ImuRawSample* out, int max, int* n, int* remaining) override;
  bool resetFifo() override;
  bool readTemperature(float* temp_c) override;
  bool checkOverflowFlag() override;

  // Frees a bus held low by a slave (up to 9 SCL clocks + STOP). Call begin() afterwards.
  void recoverBus();

  uint32_t i2cErrors() const { return i2c_errors_; }

 private:
  bool writeReg(uint8_t reg, uint8_t val);
  bool readRegs(uint8_t reg, uint8_t* buf, size_t n);
  bool is6500() const { return who_ == 0x70; }

  TwoWire& wire_;
  uint8_t who_ = 0;
  uint16_t fifo_size_ = 1024;
  uint32_t i2c_errors_ = 0;
};

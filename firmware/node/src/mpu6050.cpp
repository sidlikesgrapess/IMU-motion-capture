#include "mpu6050.h"

#include <Arduino.h>

namespace {
// Register map (MPU-6000/6050 Register Map rev 4.2)
constexpr uint8_t REG_SMPLRT_DIV = 0x19;
constexpr uint8_t REG_CONFIG = 0x1A;
constexpr uint8_t REG_GYRO_CONFIG = 0x1B;
constexpr uint8_t REG_ACCEL_CONFIG = 0x1C;
constexpr uint8_t REG_ACCEL_CONFIG2 = 0x1D;  // MPU6500 only (accel DLPF)
constexpr uint8_t REG_FIFO_EN = 0x23;
constexpr uint8_t REG_INT_PIN_CFG = 0x37;
constexpr uint8_t REG_INT_ENABLE = 0x38;
constexpr uint8_t REG_INT_STATUS = 0x3A;
constexpr uint8_t REG_TEMP_OUT_H = 0x41;
constexpr uint8_t REG_SIGNAL_PATH_RESET = 0x68;
constexpr uint8_t REG_USER_CTRL = 0x6A;
constexpr uint8_t REG_PWR_MGMT_1 = 0x6B;
constexpr uint8_t REG_PWR_MGMT_2 = 0x6C;
constexpr uint8_t REG_FIFO_COUNTH = 0x72;
constexpr uint8_t REG_FIFO_R_W = 0x74;
constexpr uint8_t REG_WHO_AM_I = 0x75;

constexpr uint8_t PWR1_DEVICE_RESET = 0x80;
constexpr uint8_t PWR1_CLKSEL_PLL_XGYRO = 0x01;
constexpr uint8_t CONFIG_DLPF_CFG_1 = 0x01;      // accel 184 Hz / gyro 188 Hz, gyro rate 1 kHz
constexpr uint8_t SMPLRT_DIV_500HZ = 0x01;       // 1 kHz / (1 + 1)
constexpr uint8_t GYRO_FS_2000 = 0x18;           // FS_SEL = 3
constexpr uint8_t ACCEL_FS_16G = 0x18;           // AFS_SEL = 3
constexpr uint8_t ACCEL2_DLPF_184 = 0x01;        // MPU6500: A_DLPF_CFG = 1 (~184 Hz), like the 6050
constexpr uint8_t FIFO_EN_XYZG_ACCEL = 0x78;     // XG | YG | ZG | ACCEL -> 12 B per sample
constexpr uint8_t INT_PIN_CFG_PULSE = 0x00;      // active high, push-pull, 50 us pulse, clear on INT_STATUS read
constexpr uint8_t INT_EN_DATA_RDY = 0x01;
constexpr uint8_t INT_STATUS_FIFO_OFLOW = 0x10;
constexpr uint8_t USER_CTRL_FIFO_EN = 0x40;
constexpr uint8_t USER_CTRL_FIFO_RESET = 0x04;

constexpr int BYTES_PER_SAMPLE = 12;
constexpr int MAX_BURST_SAMPLES = 10;  // 120 B per I2C read (Wire buffer is 128 B)
}  // namespace

bool Mpu6050::writeReg(uint8_t reg, uint8_t val) {
  wire_.beginTransmission(ADDR);
  wire_.write(reg);
  wire_.write(val);
  if (wire_.endTransmission(true) != 0) {
    i2c_errors_++;
    return false;
  }
  return true;
}

bool Mpu6050::readRegs(uint8_t reg, uint8_t* buf, size_t n) {
  wire_.beginTransmission(ADDR);
  wire_.write(reg);
  if (wire_.endTransmission(false) != 0) {  // repeated start
    i2c_errors_++;
    return false;
  }
  const size_t got = wire_.requestFrom(static_cast<uint16_t>(ADDR), n, true);
  if (got != n) {
    while (wire_.available()) wire_.read();
    i2c_errors_++;
    return false;
  }
  for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint8_t>(wire_.read());
  return true;
}

const char* Mpu6050::name() const {
  switch (who_) {
    case 0x68: return "MPU6050";
    case 0x70: return "MPU6500-compatible";
    case 0x72: return "MPU6050 clone (0x72)";
    case 0x98: return "MPU6050 clone (0x98)";
    default: return "unknown";
  }
}

void Mpu6050::recoverBus() {
  wire_.end();
  pinMode(PIN_SDA, INPUT_PULLUP);
  pinMode(PIN_SCL, OUTPUT_OPEN_DRAIN);
  digitalWrite(PIN_SCL, HIGH);
  for (int i = 0; i < 9 && digitalRead(PIN_SDA) == LOW; ++i) {  // slave releases SDA within 9 clocks
    digitalWrite(PIN_SCL, LOW);
    delayMicroseconds(5);
    digitalWrite(PIN_SCL, HIGH);
    delayMicroseconds(5);
  }
  pinMode(PIN_SDA, OUTPUT_OPEN_DRAIN);  // STOP: SDA low -> high while SCL is high
  digitalWrite(PIN_SDA, LOW);
  delayMicroseconds(5);
  digitalWrite(PIN_SDA, HIGH);
  delayMicroseconds(5);
}

bool Mpu6050::begin() {
  wire_.begin(PIN_SDA, PIN_SCL, I2C_HZ);
  wire_.setTimeOut(10);  // ms; a stuck bus must not hang the IMU task forever
  delay(50);             // power-up time

  uint8_t who = 0;
  if (!readRegs(REG_WHO_AM_I, &who, 1)) return false;
  if (who != 0x68 && who != 0x70 && who != 0x72 && who != 0x98) {
    who_ = who;
    return false;
  }
  who_ = who;
  fifo_size_ = is6500() ? 512 : 1024;

  bool ok = writeReg(REG_PWR_MGMT_1, PWR1_DEVICE_RESET);
  delay(100);
  ok &= writeReg(REG_SIGNAL_PATH_RESET, 0x07);  // gyro, accel, temp signal paths
  delay(100);
  ok &= writeReg(REG_PWR_MGMT_1, PWR1_CLKSEL_PLL_XGYRO);  // wake, PLL with X gyro reference
  delay(10);
  ok &= writeReg(REG_PWR_MGMT_2, 0x00);
  ok &= writeReg(REG_CONFIG, CONFIG_DLPF_CFG_1);
  ok &= writeReg(REG_SMPLRT_DIV, SMPLRT_DIV_500HZ);
  ok &= writeReg(REG_GYRO_CONFIG, GYRO_FS_2000);
  ok &= writeReg(REG_ACCEL_CONFIG, ACCEL_FS_16G);
  if (is6500()) ok &= writeReg(REG_ACCEL_CONFIG2, ACCEL2_DLPF_184);
  ok &= writeReg(REG_INT_PIN_CFG, INT_PIN_CFG_PULSE);
  ok &= writeReg(REG_INT_ENABLE, INT_EN_DATA_RDY);
  ok &= writeReg(REG_FIFO_EN, FIFO_EN_XYZG_ACCEL);
  if (!ok) return false;

  // Read back the configuration to catch clones that silently ignore writes.
  uint8_t cfg[4];
  if (!readRegs(REG_SMPLRT_DIV, cfg, 4)) return false;  // 0x19..0x1C
  if (cfg[0] != SMPLRT_DIV_500HZ || (cfg[1] & 0x07) != CONFIG_DLPF_CFG_1 || (cfg[2] & 0x18) != GYRO_FS_2000 ||
      (cfg[3] & 0x18) != ACCEL_FS_16G)
    return false;

  return resetFifo();
}

bool Mpu6050::resetFifo() {
  bool ok = writeReg(REG_USER_CTRL, USER_CTRL_FIFO_RESET);  // FIFO disabled + reset
  delayMicroseconds(50);
  ok &= writeReg(REG_USER_CTRL, USER_CTRL_FIFO_EN);
  uint8_t st;
  readRegs(REG_INT_STATUS, &st, 1);  // clear a stale overflow flag
  return ok;
}

bool Mpu6050::checkOverflowFlag() {
  uint8_t st = 0;
  if (!readRegs(REG_INT_STATUS, &st, 1)) return false;
  return (st & INT_STATUS_FIFO_OFLOW) != 0;
}

bool Mpu6050::readTemperature(float* temp_c) {
  uint8_t b[2];
  if (!readRegs(REG_TEMP_OUT_H, b, 2)) return false;
  const int16_t raw = static_cast<int16_t>((b[0] << 8) | b[1]);
  // MPU6050: T = raw/340 + 36.53 ; MPU6500: T = raw/333.87 + 21
  *temp_c = is6500() ? raw / 333.87f + 21.0f : raw / 340.0f + 36.53f;
  return true;
}

IImu::FifoStatus Mpu6050::readFifo(ImuRawSample* out, int max, int* n, int* remaining) {
  *n = 0;
  *remaining = 0;
  uint8_t c[2];
  if (!readRegs(REG_FIFO_COUNTH, c, 2)) return FifoStatus::Error;
  const int count = ((c[0] & 0x1F) << 8) | c[1];
  if (count >= fifo_size_ - BYTES_PER_SAMPLE) {
    // Full (or about to wrap): the 12-byte framing can no longer be trusted. Reset.
    resetFifo();
    return FifoStatus::Overflow;
  }
  // Only complete samples; a sample being written right now completes on the next read.
  const int avail = count / BYTES_PER_SAMPLE;
  const int take = avail < max ? avail : max;
  uint8_t buf[MAX_BURST_SAMPLES * BYTES_PER_SAMPLE];
  int done = 0;
  while (done < take) {
    int chunk = take - done;
    if (chunk > MAX_BURST_SAMPLES) chunk = MAX_BURST_SAMPLES;
    if (!readRegs(REG_FIFO_R_W, buf, static_cast<size_t>(chunk * BYTES_PER_SAMPLE))) {
      // Partial burst read: framing lost.
      resetFifo();
      *n = done;
      return FifoStatus::Error;
    }
    for (int i = 0; i < chunk; ++i) {
      const uint8_t* p = buf + i * BYTES_PER_SAMPLE;
      ImuRawSample& s = out[done + i];
      for (int k = 0; k < 3; ++k) {
        s.acc[k] = static_cast<int16_t>((p[2 * k] << 8) | p[2 * k + 1]);
        s.gyr[k] = static_cast<int16_t>((p[6 + 2 * k] << 8) | p[6 + 2 * k + 1]);
      }
    }
    done += chunk;
  }
  *n = done;
  *remaining = avail - done;
  return FifoStatus::Ok;
}

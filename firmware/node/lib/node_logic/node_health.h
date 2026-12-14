// node_health.h -- retry/backoff policies of the IMU task (hardware-independent, unit-tested).
#pragma once

#include <stdint.h>

namespace node {

constexpr uint32_t CAL_SAVE_MIN_INTERVAL_MS = 120000;  // flash wear: learned-bias saves at most this often
constexpr uint32_t CAL_SAVE_RETRY_MS = 5000;           // backoff after a failed NVS write
constexpr uint16_t I2C_FAIL_LIMIT = 50;                // consecutive failed FIFO reads before the IMU counts as lost
constexpr uint32_t I2C_RECOVER_INTERVAL_MS = 2000;     // between bus-recovery + re-init attempts

// When to hand a dirty calibration to the NVS writer. Explicit changes (important CRC differs) go at
// once, later bias updates at most every CAL_SAVE_MIN_INTERVAL_MS. After onFailed() it retries with backoff.
struct CalSaveGate {
  uint16_t saved_crc = 0;
  uint32_t last_ms = 0;
  uint32_t retry_ms = 0;
  bool failed = false;

  bool due(bool dirty, uint16_t crc, uint32_t ms) const {
    if (!dirty || static_cast<int32_t>(ms - retry_ms) < 0) return false;
    return failed || crc != saved_crc || ms - last_ms > CAL_SAVE_MIN_INTERVAL_MS;
  }
  void onQueued(uint16_t crc, uint32_t ms) {
    saved_crc = crc;
    last_ms = ms;
    failed = false;
  }
  void onFailed(uint32_t ms) {
    failed = true;
    retry_ms = ms + CAL_SAVE_RETRY_MS;
  }
};

// Counts consecutive I2C failures; after I2C_FAIL_LIMIT the IMU is lost and recovery is attempted at a
// limited rate.
struct I2cHealth {
  uint16_t streak = 0;
  uint32_t next_ms = 0;

  void onResult(bool ok) { streak = ok ? 0 : (streak < 0xFFFF ? streak + 1 : streak); }
  bool lost() const { return streak >= I2C_FAIL_LIMIT; }
  bool recoverDue(uint32_t ms) const { return lost() && static_cast<int32_t>(ms - next_ms) >= 0; }
  void onRecoverAttempt(uint32_t ms) { next_ms = ms + I2C_RECOVER_INTERVAL_MS; }
};

}  // namespace node

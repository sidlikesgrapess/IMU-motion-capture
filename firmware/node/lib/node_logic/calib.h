// calib.h -- node calibration data (persisted in NVS as one blob) and the pure math around it.
//
// Calibrated values (sensor frame):
//   acc_g   = acc_scale  .* (acc_raw_g   - acc_bias)
//   gyr_dps = gyr_scale  .* (gyr_raw_dps - gyro_bias(T))
// gyro_bias(T) combines the bias-vs-temperature table with the latest at-rest measurement.
#pragma once

#include <stdint.h>

#include "node_config.h"

namespace node {

struct TempBin {
  float b[3];   // gyro bias, raw dps
  uint16_t n;   // number of updates (0 = empty)
  uint16_t rsv;
};

class GyroTempTable {
 public:
  void clear();
  // EWMA update of the bin containing temp_c. Returns false if temp is outside the table.
  bool update(float temp_c, const float b[3]);
  // Interpolated bias at temp_c from populated bins. Returns false if the table is empty.
  bool eval(float temp_c, float out[3]) const;
  int populated() const;
  static int binOf(float temp_c);
  static float binCenter(int i) { return TEMP_BIN_MIN_C + (i + 0.5f) * TEMP_BIN_WIDTH_C; }
  const TempBin& bin(int i) const { return bins_[i]; }

 private:
  TempBin bins_[TEMP_BINS];
};

// NVS blob. Bump CAL_VERSION whenever the layout changes (old blobs are then ignored).
constexpr uint16_t CAL_VERSION = 1;
constexpr uint16_t CAL_MAGIC = 0x4D43;  // 'MC'

struct CalData {
  uint16_t magic;
  uint16_t version;
  uint8_t has_accel;       // 6-position cal present
  uint8_t has_gyro_scale;  // per-axis gyro scale cal present
  uint8_t has_rest_bias;   // rest_bias valid
  uint8_t rsv;
  float acc_bias[3];       // g
  float acc_scale[3];
  float gyr_scale[3];
  float rest_bias[3];      // latest at-rest gyro bias, raw dps
  float rest_temp_c;
  GyroTempTable table;
  uint16_t crc;            // CRC16 over all preceding bytes

  void setDefaults();
  void seal();              // computes crc
  bool valid() const;       // magic/version/crc and value sanity
  // Combined gyro bias at temperature T (raw dps). Returns false if nothing is known (zeros).
  bool gyroBias(float temp_c, float out[3]) const;
};

// ---- 6-position accelerometer calibration --------------------------------------------------
class AccelSixPos {
 public:
  void reset() { have_mask_ = 0; }
  // Classifies a still mean reading (raw g). Returns face index 0..5 (+X,-X,+Y,-Y,+Z,-Z) or -1.
  static int classify(const float mean_g[3]);
  // Stores the reading for its face. Returns the face index or -1 (ambiguous / duplicate).
  int add(const float mean_g[3]);
  bool complete() const { return have_mask_ == 0x3F; }
  int count() const;
  // bias = (p + m)/2, scale = 2/(p - m) per axis. Returns false if out of sanity limits.
  bool solve(float bias[3], float scale[3]) const;

 private:
  float face_[6][3] = {};
  uint8_t have_mask_ = 0;
};

// ---- Gyro scale: N full turns about each axis -----------------------------------------------
// Integration-based; fed with every IMU sample (raw dps) and the rest state.
class GyroScaleCal {
 public:
  enum class Phase : uint8_t { Idle, WaitStill, WaitMotion, Rotating, Done, Failed };
  void start(int turns);
  void abort() { phase_ = Phase::Idle; }
  // still_s: continuous still time (s); still_bias: mean raw gyro over the still window (dps).
  // Returns true when the phase changed (caller prints a prompt).
  bool feed(const float gyr_raw_dps[3], float dt_s, float still_s, const float still_bias[3]);
  Phase phase() const { return phase_; }
  int axis() const { return axis_; }
  int turns() const { return turns_; }
  const float* scale() const { return scale_; }
  float lastAngleDeg() const { return last_angle_; }
  const char* failReason() const { return fail_; }

 private:
  Phase phase_ = Phase::Idle;
  int axis_ = 0;
  int turns_ = GSCAL_DEFAULT_TURNS;
  float bias_[3] = {};
  double angle_[3] = {};
  float scale_[3] = {1, 1, 1};
  float last_angle_ = 0;
  const char* fail_ = "";
};

}  // namespace node

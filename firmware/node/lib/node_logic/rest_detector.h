// rest_detector.h -- variance-type rest detection on 10 ms block means of RAW data.
// Works with an unknown gyro bias (uses the spread of the block means inside a sliding window,
// not their magnitude), so it can bootstrap the bias on first power-up.
#pragma once

#include <stdint.h>

#include "node_config.h"

namespace node {

class RestDetector {
 public:
  void reset();
  // One 10 ms block: mean raw gyro (dps), mean raw accel (g), block duration (s).
  void addBlock(const float gyr_dps[3], const float acc_g[3], float dt_s);
  bool still() const { return still_; }
  float stillTime() const { return still_s_; }  // continuous still time (s), 0 when moving
  // Means over the current window (valid when still()).
  void windowMean(float gyr_dps[3], float acc_g[3]) const;

 private:
  float g_[REST_WINDOW_BLOCKS][3];
  float a_[REST_WINDOW_BLOCKS][3];
  int head_ = 0;
  int count_ = 0;
  bool still_ = false;
  float still_s_ = 0.f;
};

// Accumulates the gyro mean over a rest period and commits a bias every second once the rest
// period exceeds BIAS_LEARN_MIN_REST_S (SPEC 6: "auto-updated at rest > 2 s").
class BiasLearner {
 public:
  void reset();
  // Returns true when a new bias estimate is available in bias()/temp().
  bool addBlock(bool still, float still_s, const float gyr_dps[3], float temp_c, float dt_s);
  const float* bias() const { return bias_; }
  float temp() const { return temp_; }

 private:
  double sum_[3] = {};
  double sum_t_ = 0;
  uint32_t n_ = 0;
  float t_min_ = 0, t_max_ = 0;
  float since_commit_ = 0;
  float bias_[3] = {};
  float temp_ = 0;
};

}  // namespace node

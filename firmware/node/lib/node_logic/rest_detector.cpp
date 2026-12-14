#include "rest_detector.h"

#include <math.h>

namespace node {

void RestDetector::reset() {
  head_ = 0;
  count_ = 0;
  still_ = false;
  still_s_ = 0.f;
}

void RestDetector::addBlock(const float g[3], const float a[3], float dt_s) {
  for (int k = 0; k < 3; ++k) {
    g_[head_][k] = g[k];
    a_[head_][k] = a[k];
  }
  head_ = (head_ + 1) % REST_WINDOW_BLOCKS;
  if (count_ < REST_WINDOW_BLOCKS) count_++;

  bool st = count_ == REST_WINDOW_BLOCKS;
  if (st) {
    for (int k = 0; k < 3 && st; ++k) {
      float gmin = g_[0][k], gmax = gmin, amin = a_[0][k], amax = amin;
      for (int i = 1; i < REST_WINDOW_BLOCKS; ++i) {
        const float gv = g_[i][k], av = a_[i][k];
        gmin = gv < gmin ? gv : gmin;
        gmax = gv > gmax ? gv : gmax;
        amin = av < amin ? av : amin;
        amax = av > amax ? av : amax;
      }
      if (gmax - gmin > REST_GYR_RANGE_DPS || amax - amin > REST_ACC_RANGE_G) st = false;
    }
    if (st) {
      const float n = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
      if (fabsf(n - 1.0f) > REST_ACC_NORM_TOL_G) st = false;
    }
  }
  if (st) {
    // the window itself was already still: count it on the first still block
    still_s_ = still_ ? still_s_ + dt_s : REST_WINDOW_BLOCKS * dt_s;
  } else {
    still_s_ = 0.f;
  }
  still_ = st;
}

void RestDetector::windowMean(float g[3], float a[3]) const {
  for (int k = 0; k < 3; ++k) {
    float sg = 0, sa = 0;
    for (int i = 0; i < count_; ++i) {
      sg += g_[i][k];
      sa += a_[i][k];
    }
    const float n = count_ ? static_cast<float>(count_) : 1.f;
    g[k] = sg / n;
    a[k] = sa / n;
  }
}

void BiasLearner::reset() {
  for (int k = 0; k < 3; ++k) sum_[k] = 0;
  sum_t_ = 0;
  n_ = 0;
  since_commit_ = 0;
}

bool BiasLearner::addBlock(bool still, float still_s, const float g[3], float temp_c, float dt_s) {
  if (!still) {
    reset();
    return false;
  }
  if (n_ > 0 && (temp_c < t_min_ - BIAS_LEARN_MAX_TEMP_SPREAD_C || temp_c > t_max_ + BIAS_LEARN_MAX_TEMP_SPREAD_C ||
                 t_max_ - t_min_ > BIAS_LEARN_MAX_TEMP_SPREAD_C)) {
    reset();  // temperature moved: start a fresh average for the new temperature
  }
  if (n_ == 0) {
    t_min_ = t_max_ = temp_c;
  } else {
    t_min_ = temp_c < t_min_ ? temp_c : t_min_;
    t_max_ = temp_c > t_max_ ? temp_c : t_max_;
  }
  for (int k = 0; k < 3; ++k) sum_[k] += g[k];
  sum_t_ += temp_c;
  n_++;
  since_commit_ += dt_s;
  if (still_s < BIAS_LEARN_MIN_REST_S || since_commit_ < BIAS_LEARN_COMMIT_EVERY_S) return false;
  since_commit_ = 0;
  for (int k = 0; k < 3; ++k) bias_[k] = static_cast<float>(sum_[k] / n_);
  temp_ = static_cast<float>(sum_t_ / n_);
  for (int k = 0; k < 3; ++k)
    if (fabsf(bias_[k]) > GYRO_BIAS_MAX_DPS) return false;
  return true;
}

}  // namespace node

#include "imu_clock.h"

#include <math.h>

namespace node {

namespace {
constexpr float KP = 0.05f;        // phase gain
constexpr float KI = 0.0005f;      // period gain (per sample of phase error)
constexpr float TS_TOL = 0.05f;    // period clamp +-5 % of nominal
constexpr uint8_t MAX_ANOMALIES = 4;
}  // namespace

bool ImuClock::assign(int n, int64_t t_meas_newest, int64_t* out) {
  if (n <= 0) return true;
  bool ok = true;
  double t_new;
  if (!init_) {
    t_new = static_cast<double>(t_meas_newest);
    init_ = true;
    anomalies_ = 0;
  } else {
    const double pred = t_last_ + static_cast<double>(n) * ts_;
    const float err = static_cast<float>(static_cast<double>(t_meas_newest) - pred);
    if (fabsf(err) > 0.5f * ts_) {
      // INT/sample association broken (missed INT, race with FIFO write...): coast on prediction.
      ok = false;
      anomaly_total_++;
      if (++anomalies_ > MAX_ANOMALIES) {
        t_new = static_cast<double>(t_meas_newest);  // re-lock hard
        anomalies_ = 0;
      } else {
        t_new = pred;
      }
    } else {
      anomalies_ = 0;
      t_new = pred + KP * err;
      ts_ += KI * err / static_cast<float>(n);
      if (ts_ > ts_nom_ * (1 + TS_TOL)) ts_ = ts_nom_ * (1 + TS_TOL);
      if (ts_ < ts_nom_ * (1 - TS_TOL)) ts_ = ts_nom_ * (1 - TS_TOL);
    }
  }
  for (int i = 0; i < n; ++i) out[i] = static_cast<int64_t>(llround(t_new - static_cast<double>(n - 1 - i) * ts_));
  t_last_ = t_new;
  return ok;
}

}  // namespace node

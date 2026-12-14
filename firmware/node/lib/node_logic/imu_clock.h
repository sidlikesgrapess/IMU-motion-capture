// imu_clock.h -- assigns local timestamps to FIFO samples.
//
// The MPU6050 runs on its own oscillator (500 Hz nominal, PLL from the gyro). The data-ready INT
// is timestamped in an ISR; when the FIFO is drained, the newest sample in the batch corresponds to
// the most recent INT. Individual INT timestamps carry ISR latency jitter, so the sample clock is
// tracked with a PLL (phase + period) and every sample gets a smooth timestamp.
#pragma once

#include <stdint.h>

namespace node {

class ImuClock {
 public:
  explicit ImuClock(float nominal_ts_us = 2000.0f) : ts_nom_(nominal_ts_us), ts_(nominal_ts_us) {}

  // Forget phase (after a FIFO reset). The period estimate is kept.
  void resetPhase() { init_ = false; anomalies_ = 0; }
  void setPeriod(float ts_us) { ts_ = ts_us; ts_nom_ = ts_us; }
  float period() const { return ts_; }
  uint32_t anomalies() const { return anomaly_total_; }

  // n samples were drained (oldest..newest); t_meas_newest = INT timestamp of the newest sample.
  // Writes n timestamps (local us) into out[]. Returns false if the measurement was treated as an
  // anomaly (prediction used instead).
  bool assign(int n, int64_t t_meas_newest, int64_t* out);

 private:
  float ts_nom_;
  float ts_;
  bool init_ = false;
  double t_last_ = 0;  // timestamp of the last sample (double: sub-us phase accumulation)
  uint8_t anomalies_ = 0;
  uint32_t anomaly_total_ = 0;
};

}  // namespace node

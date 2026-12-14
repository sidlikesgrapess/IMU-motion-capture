// time_sync.h -- node clock -> receiver clock mapping from BEACONs (SPEC 5.2).
//
// Model:  remote(t_local) = t_local + off_ref + skew * (t_local - t_ref)
// Each beacon gives one measurement d = t_beacon - t_rx_local (+ nominal latency). The model is
// tracked with an alpha-beta filter (offset + skew); residuals larger than an adaptive gate
// (K x mean |residual|) are rejected as outliers (late RX callbacks, retransmissions...).
// Hardware-independent; times are int64 microseconds.
#pragma once

#include <stdint.h>

namespace node {

struct TimeSyncModel {
  bool valid = false;    // a model exists (may still be acquiring)
  bool synced = false;   // acquired and recent -> sample production / TX allowed
  int64_t t_ref = 0;     // local time of the last accepted update
  int64_t off_ref = 0;   // remote - local at t_ref (integer us)
  float off_frac = 0.f;  // fractional part of off_ref (us)
  float skew = 0.f;      // d(offset)/d(local), dimensionless (1e-6 = 1 ppm)

  int64_t toRemote(int64_t local) const;
  int64_t toLocal(int64_t remote) const;
};

struct TimeSyncStats {
  uint32_t accepted = 0, rejected = 0, resets = 0, timeouts = 0;
  float last_residual_us = 0.f;
  float jitter_us = 0.f;  // EWMA of |residual| of accepted beacons
};

class TimeSync {
 public:
  enum class Result : uint8_t { Init, Accepted, Rejected, Reset };

  TimeSync();
  void clear();
  // t_rx_local: local us captured in the RX callback; t_remote: receiver 40-bit us from the beacon.
  Result onBeacon(int64_t t_rx_local, int64_t t_remote);
  // Call periodically: drops sync if no beacon has been accepted for SYNC_LOST_TIMEOUT_US.
  void poll(int64_t now_local);

  bool synced() const { return model_.synced; }
  const TimeSyncModel& model() const { return model_; }
  const TimeSyncStats& stats() const { return stats_; }

 private:
  void init(int64_t t_local, int64_t d);
  TimeSyncModel model_;
  TimeSyncStats stats_;
  int64_t t_last_accept_ = 0;
  uint8_t good_count_ = 0;
  uint8_t reject_count_ = 0;
};

}  // namespace node

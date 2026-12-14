#include "time_sync.h"

#include <math.h>

#include "node_config.h"

namespace node {

static inline int64_t round_to_i64(float x) { return static_cast<int64_t>(x >= 0 ? x + 0.5f : x - 0.5f); }

int64_t TimeSyncModel::toRemote(int64_t local) const {
  const float corr = off_frac + skew * static_cast<float>(local - t_ref);
  return local + off_ref + round_to_i64(corr);
}

int64_t TimeSyncModel::toLocal(int64_t remote) const {
  // remote = local (1 + skew) + off_ref - skew t_ref + off_frac; invert around t_ref.
  const int64_t r0 = t_ref + off_ref;  // remote time at t_ref (minus off_frac)
  const float dl = (static_cast<float>(remote - r0) - off_frac) / (1.0f + skew);
  return t_ref + round_to_i64(dl);
}

TimeSync::TimeSync() { clear(); }

void TimeSync::clear() {
  model_ = TimeSyncModel{};
  stats_ = TimeSyncStats{};
  good_count_ = 0;
  reject_count_ = 0;
  t_last_accept_ = 0;
}

void TimeSync::init(int64_t t_local, int64_t d) {
  model_.valid = true;
  model_.synced = false;
  model_.t_ref = t_local;
  model_.off_ref = d;
  model_.off_frac = 0.f;
  model_.skew = 0.f;
  good_count_ = 0;
  reject_count_ = 0;
  t_last_accept_ = t_local;
  stats_.jitter_us = 0.f;
}

TimeSync::Result TimeSync::onBeacon(int64_t t_rx_local, int64_t t_remote) {
  const int64_t d = t_remote - t_rx_local + SYNC_RX_LATENCY_US;
  if (!model_.valid) {
    init(t_rx_local, d);
    stats_.resets++;
    return Result::Init;
  }
  const int64_t dt = t_rx_local - model_.t_ref;
  if (dt <= 0) {  // duplicate / reordered measurement
    stats_.rejected++;
    return Result::Rejected;
  }
  // Predicted offset at t_rx_local, as (integer part relative to off_ref) + float.
  const float pred_rel = model_.off_frac + model_.skew * static_cast<float>(dt);
  const float r = static_cast<float>(d - model_.off_ref) - pred_rel;  // residual (us)
  stats_.last_residual_us = r;

  const bool acquiring = !model_.synced;
  float gate;
  if (acquiring) {
    gate = static_cast<float>(SYNC_GATE_MAX_US);
  } else {
    gate = SYNC_GATE_K * stats_.jitter_us;
    if (gate < SYNC_GATE_MIN_US) gate = SYNC_GATE_MIN_US;
    if (gate > SYNC_GATE_MAX_US) gate = SYNC_GATE_MAX_US;
  }

  if (fabsf(r) > gate) {
    stats_.rejected++;
    reject_count_++;
    good_count_ = 0;
    if (acquiring || reject_count_ >= SYNC_MAX_REJECTS || dt > static_cast<int64_t>(SYNC_LOST_TIMEOUT_US)) {
      // Model is wrong (receiver restarted, long outage...): re-initialise from this beacon.
      init(t_rx_local, d);
      stats_.resets++;
      return Result::Reset;
    }
    return Result::Rejected;
  }

  const float a = acquiring ? SYNC_ALPHA_ACQ : SYNC_ALPHA;
  const float b = acquiring ? SYNC_BETA_ACQ : SYNC_BETA;
  // New offset at t_rx_local.
  const float new_rel = pred_rel + a * r;  // relative to old off_ref
  const int64_t new_int = static_cast<int64_t>(floorf(new_rel));
  model_.off_ref += new_int;
  model_.off_frac = new_rel - static_cast<float>(new_int);
  model_.skew += b * r / static_cast<float>(dt);
  if (model_.skew > SYNC_MAX_SKEW) model_.skew = SYNC_MAX_SKEW;
  if (model_.skew < -SYNC_MAX_SKEW) model_.skew = -SYNC_MAX_SKEW;
  model_.t_ref = t_rx_local;

  stats_.accepted++;
  reject_count_ = 0;
  t_last_accept_ = t_rx_local;
  const float ar = fabsf(r);
  stats_.jitter_us = (stats_.accepted <= 1 || stats_.jitter_us == 0.f) ? ar : stats_.jitter_us + 0.1f * (ar - stats_.jitter_us);

  if (acquiring) {
    if (ar < SYNC_ACQUIRE_TOL_US) {
      if (++good_count_ >= SYNC_ACQUIRE_COUNT) model_.synced = true;
    } else {
      good_count_ = 0;
    }
  }
  return Result::Accepted;
}

void TimeSync::poll(int64_t now_local) {
  if (model_.valid && now_local - t_last_accept_ > static_cast<int64_t>(SYNC_LOST_TIMEOUT_US)) {
    if (model_.synced) stats_.timeouts++;
    model_.synced = false;  // keep the model: the next beacon is gated against it (wide gate)
    good_count_ = 0;
  }
}

}  // namespace node

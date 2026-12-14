#include "node_pipeline.h"

#include <math.h>
#include <new>
#include <string.h>

#include "node_config.h"
#include "sample_ring.h"

namespace node {

namespace {
constexpr float DEG2RAD = 0.017453292519943295f;
constexpr float RAD2DEG = 57.29577951308232f;
constexpr float G_MS2 = 9.81f;
}  // namespace

int16_t sat_i16(float x) {
  if (x >= 32767.f) return 32767;
  if (x <= -32768.f) return -32768;
  return static_cast<int16_t>(lrintf(x));
}

int16_t to_q14(float x) { return sat_i16(x * mocap::Q14_SCALE); }

void quat_integrate(const float q[4], const float w[3], float dt, float out[4]) {
  const float wx = w[0] * dt, wy = w[1] * dt, wz = w[2] * dt;
  const float ang = sqrtf(wx * wx + wy * wy + wz * wz);
  float d[4];
  if (ang < 1e-9f) {
    d[0] = 1;
    d[1] = 0.5f * wx;
    d[2] = 0.5f * wy;
    d[3] = 0.5f * wz;
  } else {
    const float s = sinf(0.5f * ang) / ang;
    d[0] = cosf(0.5f * ang);
    d[1] = s * wx;
    d[2] = s * wy;
    d[3] = s * wz;
  }
  // Hamilton product q (x) d
  float r[4];
  r[0] = q[0] * d[0] - q[1] * d[1] - q[2] * d[2] - q[3] * d[3];
  r[1] = q[0] * d[1] + q[1] * d[0] + q[2] * d[3] - q[3] * d[2];
  r[2] = q[0] * d[2] - q[1] * d[3] + q[2] * d[0] + q[3] * d[1];
  r[3] = q[0] * d[3] + q[1] * d[2] - q[2] * d[1] + q[3] * d[0];
  const float n = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
  for (int k = 0; k < 4; ++k) out[k] = r[k] / n;
}

NodePipeline::~NodePipeline() {
  if (vqf_) vqf_->~VQF();
}

void NodePipeline::begin(const CalData& cal, float ts_us, SampleSink sink, void* sink_ctx) {
  cal_ = cal;
  if (!cal_.valid()) cal_.setDefaults();
  sink_ = sink;
  sink_ctx_ = sink_ctx;
  ts_s_ = ts_us * 1e-6f;
  if (vqf_) vqf_->~VQF();
  VQFParams p;
  p.tauAcc = VQF_TAU_ACC_S;
  p.restBiasEstEnabled = true;
  p.motionBiasEstEnabled = true;
  p.magDistRejectionEnabled = false;
  vqf_ = new (vqf_mem_) VQF(p, ts_s_);
  rest_.reset();
  learner_.reset();
  blk_n_ = 0;
  for (int k = 0; k < 3; ++k) blk_g_[k] = blk_a_[k] = 0.f;
  grid_active_ = false;
  acal_active_ = false;
  gscal_.abort();
  temp_bias_eval_ = -1000.f;
  refreshBias();
}

void NodePipeline::refreshBias() {
  bias_valid_ = cal_.gyroBias(temp_c_, bias_cur_);
  temp_bias_eval_ = temp_c_;
}

void NodePipeline::setTemperature(float temp_c) {
  temp_c_ = temp_c;
  if (fabsf(temp_c - temp_bias_eval_) >= 0.1f) {
    float old[3] = {bias_cur_[0], bias_cur_[1], bias_cur_[2]};
    refreshBias();
    // Keep VQF's residual bias consistent with the new input offset.
    if (vqf_) {
      vqf_real_t r[3];
      vqf_->getBiasEstimate(r);
      for (int k = 0; k < 3; ++k) r[k] -= cal_.gyr_scale[k] * (bias_cur_[k] - old[k]) * DEG2RAD;
      vqf_->setBiasEstimate(r, -1);
    }
  }
}

void NodePipeline::emitEvent(uint8_t code, int a, int b, const float* v, const float* w, const char* text) {
  CalEvent e;
  memset(&e, 0, sizeof e);
  e.code = code;
  e.a = static_cast<int8_t>(a);
  e.b = static_cast<int8_t>(b);
  if (v) memcpy(e.v, v, sizeof e.v);
  if (w) memcpy(e.w, w, sizeof e.w);
  e.text = text;
  events_.push(e);  // dropped if the console is not draining (never blocks)
}

uint8_t NodePipeline::statusBits(bool synced) const {
  uint8_t s = 0;
  if (synced) s |= mocap::ST_TIME_SYNCED;
  if (bias_valid_) s |= mocap::ST_GYRO_BIAS_VALID;
  if (cal_.has_accel) s |= mocap::ST_ACCEL_CAL;
  if (cal_.has_gyro_scale) s |= mocap::ST_GYRO_SCALE_CAL;
  return s;
}

void NodePipeline::quat(float q[4]) const {
  if (!vqf_) {
    q[0] = 1;
    q[1] = q[2] = q[3] = 0;
    return;
  }
  vqf_real_t t[4];
  vqf_->getQuat6D(t);
  for (int k = 0; k < 4; ++k) q[k] = static_cast<float>(t[k]);
}

void NodePipeline::vqfBias(float out[3]) const {
  vqf_real_t r[3] = {0, 0, 0};
  if (vqf_) vqf_->getBiasEstimate(r);
  for (int k = 0; k < 3; ++k) out[k] = static_cast<float>(r[k]) * RAD2DEG;
}

void NodePipeline::process(const int16_t a_raw[3], const int16_t g_raw[3], int64_t t_local_us,
                           const TimeSyncModel& sync) {
  if (!vqf_) return;
  n_samples_++;
  float ag[3], gd[3], ac[3], gc[3];
  uint8_t sat = 0;
  for (int k = 0; k < 3; ++k) {
    ag[k] = static_cast<float>(a_raw[k]) / ACC_LSB_PER_G;
    gd[k] = static_cast<float>(g_raw[k]) / GYR_LSB_PER_DPS;
    if (a_raw[k] > SAT_THRESHOLD || a_raw[k] < -SAT_THRESHOLD) sat |= mocap::FL_ACC_SAT;
    if (g_raw[k] > SAT_THRESHOLD || g_raw[k] < -SAT_THRESHOLD) sat |= mocap::FL_GYR_SAT;
    ac[k] = cal_.has_accel ? cal_.acc_scale[k] * (ag[k] - cal_.acc_bias[k]) : ag[k];
    gc[k] = cal_.gyr_scale[k] * (gd[k] - bias_cur_[k]);
  }

  // ---- fusion (VQF, 6D) ----
  vqf_real_t vg[3], va[3];
  for (int k = 0; k < 3; ++k) {
    vg[k] = gc[k] * DEG2RAD;
    va[k] = ac[k] * G_MS2;
  }
  vqf_->update(vg, va);
  vqf_real_t vq[4], vb[3];
  vqf_->getQuat6D(vq);
  vqf_->getBiasEstimate(vb);
  float q[4], w[3], gout[3];
  for (int k = 0; k < 4; ++k) q[k] = static_cast<float>(vq[k]);
  for (int k = 0; k < 3; ++k) {
    w[k] = static_cast<float>(vg[k] - vb[k]);  // rad/s, residual bias removed
    gout[k] = w[k] * RAD2DEG;
  }

  // ---- gyro scale procedure: integrates every raw sample ----
  if (gscal_.phase() != GyroScaleCal::Phase::Idle && gscal_.phase() != GyroScaleCal::Phase::Done &&
      gscal_.phase() != GyroScaleCal::Phase::Failed) {
    float gm[3], am[3];
    rest_.windowMean(gm, am);
    const int axis_before = gscal_.axis();
    if (gscal_.feed(gd, ts_s_, rest_.stillTime(), gm)) {
      switch (gscal_.phase()) {
        case GyroScaleCal::Phase::WaitMotion:
          if (gscal_.axis() != axis_before) {
            float v[3] = {gscal_.scale()[axis_before], gscal_.lastAngleDeg(), 0};
            emitEvent(CalEvent::GscalAxisDone, axis_before, 0, v);
          }
          emitEvent(CalEvent::GscalRotate, gscal_.axis(), gscal_.turns());
          break;
        case GyroScaleCal::Phase::Rotating:
          emitEvent(CalEvent::GscalRotating, gscal_.axis());
          break;
        case GyroScaleCal::Phase::Done: {
          float v[3] = {gscal_.scale()[2], gscal_.lastAngleDeg(), 0};
          emitEvent(CalEvent::GscalAxisDone, 2, 0, v);
          for (int k = 0; k < 3; ++k) cal_.gyr_scale[k] = gscal_.scale()[k];
          cal_.has_gyro_scale = 1;
          cal_.seal();
          dirty_ = true;
          emitEvent(CalEvent::GscalDone, 0, 0, cal_.gyr_scale);
          break;
        }
        case GyroScaleCal::Phase::Failed:
          emitEvent(CalEvent::GscalFail, gscal_.axis(), 0, nullptr, nullptr, gscal_.failReason());
          break;
        default:
          break;
      }
    }
  }

  // ---- 10 ms local blocks: rest detection, bias learning, accel cal ----
  for (int k = 0; k < 3; ++k) {
    blk_g_[k] += gd[k];
    blk_a_[k] += ag[k];
  }
  if (++blk_n_ >= BLOCK_SAMPLES) processBlock();

  // ---- synced 10 ms output grid ----
  if (sync.synced) {
    const int64_t t_remote = sync.toRemote(t_local_us - IMU_GROUP_DELAY_US);
    gridAdd(t_remote, ac, gout, q, w, sat);
  } else {
    grid_active_ = false;
  }
}

void NodePipeline::processBlock() {
  float g[3], a[3];
  for (int k = 0; k < 3; ++k) {
    g[k] = blk_g_[k] / blk_n_;
    a[k] = blk_a_[k] / blk_n_;
    blk_g_[k] = blk_a_[k] = 0.f;
  }
  const float dt = blk_n_ * ts_s_;
  blk_n_ = 0;
  rest_.addBlock(g, a, dt);

  if (learner_.addBlock(rest_.still(), rest_.stillTime(), g, temp_c_, dt)) {
    const float* b = learner_.bias();
    float old[3] = {bias_cur_[0], bias_cur_[1], bias_cur_[2]};
    for (int k = 0; k < 3; ++k) cal_.rest_bias[k] = b[k];
    cal_.rest_temp_c = learner_.temp();
    cal_.has_rest_bias = 1;
    cal_.table.update(learner_.temp(), b);
    cal_.seal();
    dirty_ = true;
    refreshBias();
    vqf_real_t r[3];
    vqf_->getBiasEstimate(r);
    for (int k = 0; k < 3; ++k) r[k] -= cal_.gyr_scale[k] * (bias_cur_[k] - old[k]) * DEG2RAD;
    vqf_->setBiasEstimate(r, -1);
    float tw[3] = {learner_.temp(), 0, 0};
    emitEvent(CalEvent::BiasLearned, 0, 0, b, tw);
  }

  if (acal_active_) {
    if (!rest_.still()) {
      acal_need_motion_ = false;
    } else if (!acal_need_motion_ && rest_.stillTime() >= ACAL_STILL_S) {
      float gm[3], am[3];
      rest_.windowMean(gm, am);
      const int face = acal_.add(am);
      acal_need_motion_ = true;  // one capture per placement
      if (face >= 0) {
        emitEvent(CalEvent::AcalFace, face, acal_.count(), am);
        if (acal_.complete()) {
          float bias[3], scale[3];
          acal_active_ = false;
          if (acal_.solve(bias, scale)) {
            for (int k = 0; k < 3; ++k) {
              cal_.acc_bias[k] = bias[k];
              cal_.acc_scale[k] = scale[k];
            }
            cal_.has_accel = 1;
            cal_.seal();
            dirty_ = true;
            emitEvent(CalEvent::AcalDone, 0, 0, bias, scale);
          } else {
            emitEvent(CalEvent::AcalFail, 0, 0, nullptr, nullptr, "solution outside sanity limits");
          }
        }
      }
    }
  }
}

void NodePipeline::startAccelCal() {
  gscal_.abort();
  acal_.reset();
  acal_active_ = true;
  acal_need_motion_ = false;
  emitEvent(CalEvent::AcalStart);
}

void NodePipeline::startGyroScaleCal(int turns) {
  acal_active_ = false;
  gscal_.start(turns);
  emitEvent(CalEvent::GscalStart, gscal_.turns());
}

void NodePipeline::abortCal() {
  acal_active_ = false;
  gscal_.abort();
}

void NodePipeline::clearCal() {
  abortCal();
  cal_.setDefaults();
  dirty_ = true;
  refreshBias();
  if (vqf_) vqf_->resetState();
  emitEvent(CalEvent::CalCleared);
}

void NodePipeline::gridAdd(int64_t t, const float acc_g[3], const float gyr_dps[3], const float q[4],
                           const float w_rad[3], uint8_t sat) {
  const int64_t P = mocap::SAMPLE_PERIOD_US;
  if (grid_active_ && (t - next_grid_ > GRID_MAX_JUMP_US || next_grid_ - t > GRID_MAX_JUMP_US)) grid_active_ = false;
  if (!grid_active_) {
    next_grid_ = ((t + P - 1) / P) * P;  // first instant >= t (t > 0)
    grid_active_ = true;
    grid_first_ = true;  // the first interval is partial: not emitted
    sum_n_ = 0;
    sat_ = 0;
    for (int k = 0; k < 3; ++k) sum_a_[k] = sum_g_[k] = 0.f;
  }
  while (t > next_grid_) {
    gridClose(next_grid_);
    next_grid_ += P;
  }
  for (int k = 0; k < 3; ++k) {
    sum_a_[k] += acc_g[k];
    sum_g_[k] += gyr_dps[k];
    last_w_[k] = w_rad[k];
  }
  for (int k = 0; k < 4; ++k) last_q_[k] = q[k];
  last_t_ = t;
  sat_ |= sat;
  sum_n_++;
}

void NodePipeline::gridClose(int64_t tk) {
  if (!grid_first_ && sum_n_ >= GRID_MIN_SAMPLES && sink_) {
    mocap::SampleRecord r;
    r.t_us = static_cast<uint32_t>(tk);
    float dt = static_cast<float>(tk - last_t_) * 1e-6f;  // extrapolate q to the grid instant
    if (dt < 0.f) dt = 0.f;
    if (dt > 0.01f) dt = 0.01f;
    float qk[4];
    quat_integrate(last_q_, last_w_, dt, qk);
    for (int k = 0; k < 4; ++k) r.q[k] = to_q14(qk[k]);
    const float inv = 1.0f / static_cast<float>(sum_n_);
    for (int k = 0; k < 3; ++k) {
      r.acc[k] = sat_i16(sum_a_[k] * inv * 1000.0f);              // g -> mg
      r.gyr[k] = sat_i16(sum_g_[k] * inv / mocap::GYR_LSB_DPS);   // dps -> 0.1 dps
    }
    r.flags = static_cast<uint8_t>(sat_ | (rest_.still() ? mocap::FL_AT_REST : 0));
    r.rsv = 0;
    emitted_++;
    sink_(sink_ctx_, grid_seq(tk), r);
  }
  grid_first_ = false;
  sum_n_ = 0;
  sat_ = 0;
  for (int k = 0; k < 3; ++k) sum_a_[k] = sum_g_[k] = 0.f;
}

}  // namespace node

#include "calib.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "crc16.h"

namespace node {

// ---- GyroTempTable --------------------------------------------------------------------------
void GyroTempTable::clear() { memset(bins_, 0, sizeof bins_); }

int GyroTempTable::binOf(float temp_c) {
  const float x = (temp_c - TEMP_BIN_MIN_C) / TEMP_BIN_WIDTH_C;
  if (!(x >= 0.f) || x >= static_cast<float>(TEMP_BINS)) return -1;
  return static_cast<int>(x);
}

bool GyroTempTable::update(float temp_c, const float b[3]) {
  const int i = binOf(temp_c);
  if (i < 0) return false;
  TempBin& bin = bins_[i];
  if (bin.n == 0) {
    for (int k = 0; k < 3; ++k) bin.b[k] = b[k];
    bin.n = 1;
  } else {
    const uint16_t n = bin.n < TEMP_BIN_EWMA_N ? static_cast<uint16_t>(bin.n + 1) : TEMP_BIN_EWMA_N;
    const float w = 1.0f / static_cast<float>(n);
    for (int k = 0; k < 3; ++k) bin.b[k] += w * (b[k] - bin.b[k]);
    if (bin.n < 0xFFFF) bin.n++;
  }
  return true;
}

int GyroTempTable::populated() const {
  int c = 0;
  for (int i = 0; i < TEMP_BINS; ++i) c += bins_[i].n ? 1 : 0;
  return c;
}

bool GyroTempTable::eval(float temp_c, float out[3]) const {
  // Nearest populated bin centres below and above temp_c; linear interpolation between them,
  // constant extrapolation outside.
  int lo = -1, hi = -1;
  for (int i = 0; i < TEMP_BINS; ++i) {
    if (!bins_[i].n) continue;
    const float c = binCenter(i);
    if (c <= temp_c) lo = i;
    if (c >= temp_c && hi < 0) hi = i;
  }
  if (lo < 0 && hi < 0) {
    out[0] = out[1] = out[2] = 0.f;
    return false;
  }
  if (lo < 0) lo = hi;
  if (hi < 0) hi = lo;
  if (lo == hi) {
    for (int k = 0; k < 3; ++k) out[k] = bins_[lo].b[k];
    return true;
  }
  const float c0 = binCenter(lo), c1 = binCenter(hi);
  const float f = (temp_c - c0) / (c1 - c0);
  for (int k = 0; k < 3; ++k) out[k] = bins_[lo].b[k] + f * (bins_[hi].b[k] - bins_[lo].b[k]);
  return true;
}

// ---- CalData --------------------------------------------------------------------------------
void CalData::setDefaults() {
  memset(this, 0, sizeof *this);
  magic = CAL_MAGIC;
  version = CAL_VERSION;
  for (int k = 0; k < 3; ++k) {
    acc_scale[k] = 1.f;
    gyr_scale[k] = 1.f;
  }
  rest_temp_c = 25.f;
  table.clear();
  seal();
}

void CalData::seal() { crc = mocap::crc16(this, offsetof(CalData, crc)); }

bool CalData::valid() const {
  if (magic != CAL_MAGIC || version != CAL_VERSION) return false;
  if (crc != mocap::crc16(this, offsetof(CalData, crc))) return false;
  for (int k = 0; k < 3; ++k) {
    if (!(acc_scale[k] > 0.5f && acc_scale[k] < 1.5f)) return false;
    if (!(gyr_scale[k] > 0.5f && gyr_scale[k] < 1.5f)) return false;
    if (!(fabsf(acc_bias[k]) < 1.0f)) return false;
    if (!(fabsf(rest_bias[k]) < 2 * GYRO_BIAS_MAX_DPS)) return false;
  }
  return true;
}

bool CalData::gyroBias(float temp_c, float out[3]) const {
  float tb[3];
  const bool have_table = table.eval(temp_c, tb);
  if (have_table && table.populated() >= 2 && has_rest_bias) {
    // Table gives the temperature shape; anchor it on the latest rest measurement.
    float tr[3];
    table.eval(rest_temp_c, tr);
    for (int k = 0; k < 3; ++k) out[k] = tb[k] + (rest_bias[k] - tr[k]);
    return true;
  }
  if (has_rest_bias) {
    for (int k = 0; k < 3; ++k) out[k] = rest_bias[k];
    return true;
  }
  if (have_table) {
    for (int k = 0; k < 3; ++k) out[k] = tb[k];
    return true;
  }
  out[0] = out[1] = out[2] = 0.f;
  return false;
}

// ---- AccelSixPos ----------------------------------------------------------------------------
int AccelSixPos::classify(const float m[3]) {
  int ax = 0;
  for (int k = 1; k < 3; ++k)
    if (fabsf(m[k]) > fabsf(m[ax])) ax = k;
  if (fabsf(m[ax]) < ACAL_AXIS_MIN_G) return -1;
  for (int k = 0; k < 3; ++k)
    if (k != ax && fabsf(m[k]) > ACAL_OFFAXIS_MAX_G) return -1;
  return ax * 2 + (m[ax] > 0 ? 0 : 1);
}

int AccelSixPos::add(const float m[3]) {
  const int f = classify(m);
  if (f < 0 || (have_mask_ & (1u << f))) return -1;
  for (int k = 0; k < 3; ++k) face_[f][k] = m[k];
  have_mask_ |= static_cast<uint8_t>(1u << f);
  return f;
}

int AccelSixPos::count() const {
  int c = 0;
  for (int f = 0; f < 6; ++f) c += (have_mask_ >> f) & 1;
  return c;
}

bool AccelSixPos::solve(float bias[3], float scale[3]) const {
  if (!complete()) return false;
  for (int k = 0; k < 3; ++k) {
    const float p = face_[2 * k][k];
    const float m = face_[2 * k + 1][k];
    const float span = p - m;
    if (span <= 0.f) return false;
    bias[k] = 0.5f * (p + m);
    scale[k] = 2.0f / span;
    if (scale[k] < ACAL_SCALE_MIN || scale[k] > ACAL_SCALE_MAX || fabsf(bias[k]) > ACAL_BIAS_MAX_G) return false;
  }
  return true;
}

// ---- GyroScaleCal ---------------------------------------------------------------------------
void GyroScaleCal::start(int turns) {
  turns_ = turns > 0 ? turns : GSCAL_DEFAULT_TURNS;
  axis_ = 0;
  for (int k = 0; k < 3; ++k) {
    scale_[k] = 1.f;
    angle_[k] = 0;
  }
  fail_ = "";
  phase_ = Phase::WaitStill;
}

bool GyroScaleCal::feed(const float g[3], float dt_s, float still_s, const float still_bias[3]) {
  switch (phase_) {
    case Phase::Idle:
    case Phase::Done:
    case Phase::Failed:
      return false;
    case Phase::WaitStill:
      if (still_s >= GSCAL_STILL_S) {
        for (int k = 0; k < 3; ++k) {
          bias_[k] = still_bias[k];
          angle_[k] = 0;
        }
        phase_ = Phase::WaitMotion;
        return true;
      }
      return false;
    case Phase::WaitMotion:
    case Phase::Rotating: {
      float n2 = 0;
      for (int k = 0; k < 3; ++k) {
        const float w = g[k] - bias_[k];
        angle_[k] += static_cast<double>(w) * dt_s;
        n2 += w * w;
      }
      if (phase_ == Phase::WaitMotion) {
        if (n2 > GSCAL_MIN_MOTION_DPS * GSCAL_MIN_MOTION_DPS) {
          phase_ = Phase::Rotating;
          return true;
        }
        if (still_s >= GSCAL_STILL_S) {  // keep the bias fresh while waiting
          for (int k = 0; k < 3; ++k) {
            bias_[k] = still_bias[k];
            angle_[k] = 0;
          }
        }
        return false;
      }
      // still_s only updates once per 10 ms block, so right after motion starts it is still stale
      // (>= 1 s): also require the current sample to be quiet before declaring the turn finished.
      if (still_s < GSCAL_STILL_S || n2 > GSCAL_MIN_MOTION_DPS * GSCAL_MIN_MOTION_DPS) return false;
      // Rotation finished: evaluate this axis.
      const float target = 360.f * static_cast<float>(turns_);
      const float a = static_cast<float>(fabs(angle_[axis_]));
      last_angle_ = static_cast<float>(angle_[axis_]);
      for (int k = 0; k < 3; ++k) {
        if (k != axis_ && fabs(angle_[k]) > GSCAL_OFFAXIS_MAX_FRAC * target) {
          fail_ = "too much rotation about another axis";
          phase_ = Phase::Failed;
          return true;
        }
      }
      const float s = (a > 0.f) ? target / a : 0.f;
      if (s < GSCAL_SCALE_MIN || s > GSCAL_SCALE_MAX) {
        fail_ = "measured angle not within 10 % of N turns";
        phase_ = Phase::Failed;
        return true;
      }
      scale_[axis_] = s;
      if (++axis_ >= 3) {
        phase_ = Phase::Done;
        return true;
      }
      // Still now: take a fresh bias and wait for the next axis.
      for (int k = 0; k < 3; ++k) {
        bias_[k] = still_bias[k];
        angle_[k] = 0;
      }
      phase_ = Phase::WaitMotion;
      return true;
    }
  }
  return false;
}

}  // namespace node

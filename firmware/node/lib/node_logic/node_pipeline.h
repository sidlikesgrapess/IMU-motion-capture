// node_pipeline.h -- everything between "raw FIFO sample + local timestamp" and "10 ms sample
// record on the synced grid": calibration, VQF fusion (500 Hz, 6D, rest bias estimation), rest
// detection, gyro bias learning, calibration procedures and grid binning (SPEC 5.1, 6).
// Hardware-independent and allocation-free (VQF is constructed in place).
#pragma once

#include <stdint.h>

#include "calib.h"
#include "mocap_proto.h"
#include "rest_detector.h"
#include "spsc_ring.h"
#include "time_sync.h"
#include "vqf.hpp"

namespace node {

// Calibration-procedure events, formatted by the console task (keeps printf out of the IMU task).
struct CalEvent {
  enum Code : uint8_t {
    AcalStart,       // place on 6 faces
    AcalFace,        // a = face index (0..5: +X,-X,+Y,-Y,+Z,-Z), b = faces captured
    AcalDone,        // v = bias (g), w = scale
    AcalFail,
    GscalStart,      // a = turns
    GscalRotate,     // a = axis, b = turns: rotate now
    GscalRotating,   // a = axis
    GscalAxisDone,   // a = axis, v[0] = scale, v[1] = measured angle (deg)
    GscalDone,       // v = scales
    GscalFail,       // a = axis, reason in failText
    BiasLearned,     // v = bias (raw dps), w[0] = temperature
    CalCleared,
  };
  uint8_t code;
  int8_t a, b;
  float v[3];
  float w[3];
  const char* text;
};

using SampleSink = void (*)(void* ctx, uint16_t seq, const mocap::SampleRecord& rec);

class NodePipeline {
 public:
  NodePipeline() = default;
  NodePipeline(const NodePipeline&) = delete;
  NodePipeline& operator=(const NodePipeline&) = delete;
  ~NodePipeline();

  // ts_us: measured IMU sample period. Safe to call again (re-creates the VQF in place).
  void begin(const CalData& cal, float ts_us, SampleSink sink, void* sink_ctx);

  void setTemperature(float temp_c);
  // One FIFO sample. t_local_us = timestamp of the data-ready event (local esp_timer time).
  void process(const int16_t acc_raw[3], const int16_t gyr_raw[3], int64_t t_local_us, const TimeSyncModel& sync);
  // Forget sub-interval state (FIFO reset / data gap); the grid restarts at the next sample.
  void resetGrid() { grid_active_ = false; }

  // Commands (call from the task that owns the pipeline).
  void startAccelCal();
  void startGyroScaleCal(int turns);
  void abortCal();
  void clearCal();
  bool calibrating() const { return acal_active_ || gscal_.phase() == GyroScaleCal::Phase::WaitStill ||
                                    gscal_.phase() == GyroScaleCal::Phase::WaitMotion ||
                                    gscal_.phase() == GyroScaleCal::Phase::Rotating; }

  // Calibration persistence: dirty() is set whenever cal() changed.
  const CalData& cal() const { return cal_; }
  bool dirty() const { return dirty_; }
  void clearDirty() { dirty_ = false; }
  void markDirty() { dirty_ = true; }  // a save of this cal failed: retry

  mocap::SpscRing<CalEvent, 16>& events() { return events_; }

  // Status
  uint8_t statusBits(bool synced) const;
  void quat(float q[4]) const;              // latest fused orientation (w,x,y,z), sensor -> Wi
  bool atRest() const { return rest_.still(); }
  float stillTime() const { return rest_.stillTime(); }
  bool biasValid() const { return bias_valid_; }
  const float* gyroBias() const { return bias_cur_; }
  void vqfBias(float out_dps[3]) const;
  float temperature() const { return temp_c_; }
  uint32_t emitted() const { return emitted_; }
  uint32_t samples() const { return n_samples_; }

 private:
  void processBlock();
  void gridAdd(int64_t t, const float acc_g[3], const float gyr_dps[3], const float q[4], const float w_rad[3],
               uint8_t sat);
  void gridClose(int64_t tk);
  void refreshBias();
  void emitEvent(uint8_t code, int a = 0, int b = 0, const float* v = nullptr, const float* w = nullptr,
                 const char* text = nullptr);

  // ---- state ----
  alignas(VQF) unsigned char vqf_mem_[sizeof(VQF)];
  VQF* vqf_ = nullptr;
  CalData cal_;
  bool dirty_ = false;
  float ts_s_ = 0.002f;
  float temp_c_ = 25.f;
  float temp_bias_eval_ = -1000.f;
  float bias_cur_[3] = {};
  bool bias_valid_ = false;
  SampleSink sink_ = nullptr;
  void* sink_ctx_ = nullptr;
  uint32_t n_samples_ = 0;
  uint32_t emitted_ = 0;

  // block accumulation (local, count based)
  float blk_g_[3] = {}, blk_a_[3] = {};
  int blk_n_ = 0;
  RestDetector rest_;
  BiasLearner learner_;

  // procedures
  bool acal_active_ = false;
  bool acal_need_motion_ = false;
  AccelSixPos acal_;
  GyroScaleCal gscal_;

  // grid
  bool grid_active_ = false;
  bool grid_first_ = true;
  int64_t next_grid_ = 0;
  float sum_a_[3] = {}, sum_g_[3] = {};
  int sum_n_ = 0;
  uint8_t sat_ = 0;
  float last_q_[4] = {1, 0, 0, 0};
  float last_w_[3] = {};
  int64_t last_t_ = 0;

  mocap::SpscRing<CalEvent, 16> events_;
};

// Helpers (exposed for tests)
int16_t to_q14(float x);
int16_t sat_i16(float x);
// q_out = q (x) exp(w dt / 2): integrates a body-frame angular rate (rad/s) for dt seconds.
void quat_integrate(const float q[4], const float w[3], float dt, float out[4]);

}  // namespace node

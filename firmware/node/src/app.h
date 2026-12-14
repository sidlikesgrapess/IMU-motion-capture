// app.h -- state shared between the node's tasks.
//
// Task layout (ESP32 dual core):
//   core 1  imu task (prio 10)  : FIFO drain, pipeline (VQF), time-sync filter, sample production
//   core 1  loopTask (prio 1)   : console, NVS writes, LED, battery
//   core 0  WiFi task           : ESP-NOW RX callback -> beacon queue
//   core 0  esp_timer task (22) : TDMA slot timer -> NODE_FRAME TX
#pragma once

#include <Arduino.h>

#include <atomic>

#include "calib.h"
#include "mocap_proto.h"
#include "node_pipeline.h"
#include "sample_ring.h"
#include "spsc_ring.h"
#include "time_sync.h"

#ifndef MOCAP_DEFAULT_CHANNEL
#define MOCAP_DEFAULT_CHANNEL 1
#endif
#ifndef MOCAP_BATT_DIVIDER
#define MOCAP_BATT_DIVIDER 2.0f
#endif

constexpr int PIN_LED = 2;
constexpr int PIN_BATT = 34;  // ADC1_CH6

struct BeaconRx {
  int64_t t_rx_local;  // esp_timer_get_time() in the RX callback
  int64_t t_remote;    // 40-bit receiver time from the beacon
  int32_t rx_ts_delta; // (uint32)esp_timer - rx_ctrl->timestamp, diagnostic only
};

struct Command {
  enum Code : uint8_t { AccelCal, GyroScaleCal, ClearCal, AbortCal };
  uint8_t code;
  int16_t arg;
};

// Snapshot published by the IMU task for the console / LED (under g_mux).
struct NodeStatus {
  uint8_t who_am_i;
  float imu_ts_us;
  float temp_c;
  float q[4];
  float bias[3];       // learned/table bias, raw dps
  float vqf_bias[3];   // VQF residual bias, dps
  bool bias_valid;
  bool at_rest;
  float still_s;
  bool calibrating;
  uint8_t status_bits;
  uint32_t samples;
  uint32_t emitted;
  uint32_t fifo_overflows;
  uint32_t fifo_errors;
  uint32_t clock_anomalies;
  uint32_t fuse_us_max;  // worst pipeline time per FIFO drain (us), reset each publish
  uint32_t fuse_us_avg;
  node::TimeSyncStats sync_stats;
  float skew_ppm;
  int32_t rx_ts_delta_min, rx_ts_delta_max;
};

// ---- globals (defined in main.cpp) ----
extern portMUX_TYPE g_mux;
extern node::TimeSyncModel g_sync;  // published by the IMU task
extern node::SampleRing g_ring;     // produced samples (IMU task -> TDMA timer)
extern NodeStatus g_status;
extern std::atomic<uint8_t> g_node_id;
extern std::atomic<uint8_t> g_status_bits;
extern std::atomic<uint8_t> g_batt_code;  // 20 mV / LSB
extern std::atomic<int8_t> g_temp_c;
extern std::atomic<bool> g_imu_ok;
extern std::atomic<bool> g_booting;
extern mocap::SpscRing<BeaconRx, 8> g_beacons;
extern mocap::SpscRing<Command, 8> g_cmds;
extern node::NodePipeline g_pipe;  // owned by the IMU task (events() is read by the console)
extern float g_q_live[4];          // latest fused quaternion (under g_mux), for `stream on`
extern bool g_rest_live;

// Calibration hand-off IMU task -> loopTask for NVS writes.
extern node::CalData g_cal_save;
extern std::atomic<bool> g_cal_save_pending;

// ---- radio.cpp ----
struct RadioStats {
  uint32_t tx_ok, tx_err, tx_skipped_stale, tx_skipped_slot, beacons_rx, beacons_bad, rate_cfg_err;
  bool rate_api_ok;
};
extern RadioStats g_radio;
bool radio_begin(uint8_t channel);
void radio_start_tdma();

// ---- storage.cpp ----
struct Settings {
  uint8_t node_id;
  uint8_t channel;
  float batt_div;
};
extern Settings g_settings;
void storage_begin();
bool storage_load_cal(node::CalData* cal);
bool storage_save_cal(const node::CalData& cal);
bool storage_save_settings();

// ---- console.cpp ----
void console_poll();
void console_drain_events();
void console_stream_tick();
float battery_volts();

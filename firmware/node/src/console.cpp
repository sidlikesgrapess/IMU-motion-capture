// console.cpp -- serial console at 115200 (SPEC 6).
//   id <n>               set node id 0..14 (saved to NVS, applied immediately)
//   cal accel            6-position accelerometer calibration (guided)
//   cal gyroscale [N]    per-axis gyro scale: N full turns about each axis (default 5)
//   cal clear            erase all calibration (bias, table, accel, gyro scale)
//   cal abort            abort a running calibration
//   status               print state
//   stream on|off        print orientation at 50 Hz (M2 testing)
// Extensions: chan <1..13> (reboot to apply), batt_div <ratio>, reboot, help
#include <Arduino.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "app.h"

static char s_line[80];
static size_t s_len = 0;
static bool s_stream = false;
static const char* kFace[6] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
static const char* kAxis[3] = {"X", "Y", "Z"};

float battery_volts() {
  uint32_t mv = 0;
  for (int i = 0; i < 16; ++i) mv += analogReadMilliVolts(PIN_BATT);
  return (mv / 16.0f) * g_settings.batt_div / 1000.0f;
}

static void help() {
  Serial.println(
      "commands: id <0..14> | cal accel | cal gyroscale [N] | cal clear | cal abort | status | stream on|off |\n"
      "          chan <1..13> | batt_div <ratio> | reboot | help");
}

static void send_cmd(uint8_t code, int16_t arg = 0) {
  Command c;
  c.code = code;
  c.arg = arg;
  if (!g_cmds.push(c)) Serial.println("command queue full");
}

static void print_status() {
  NodeStatus s;
  node::TimeSyncModel m;
  portENTER_CRITICAL(&g_mux);
  s = g_status;
  m = g_sync;
  portEXIT_CRITICAL(&g_mux);
  const RadioStats r = g_radio;
  Serial.printf("node_id      %u%s\n", g_node_id.load(), g_node_id.load() < mocap::N_SEG ? "" : " (NOT SET: use `id <n>`)");
  Serial.printf("channel      %u   batt %.2f V (div %.3f)\n", g_settings.channel, battery_volts(), g_settings.batt_div);
  Serial.printf("imu          %s who=0x%02X period=%.2f us temp=%.1f C\n", g_imu_ok.load() ? "ok" : "FAIL", s.who_am_i,
                s.imu_ts_us, s.temp_c);
  Serial.printf("fifo         overflows=%lu errors=%lu clock_anomalies=%lu samples=%lu emitted=%lu\n",
                (unsigned long)s.fifo_overflows, (unsigned long)s.fifo_errors, (unsigned long)s.clock_anomalies,
                (unsigned long)s.samples, (unsigned long)s.emitted);
  Serial.printf("fusion       avg %lu us/sample, max %lu us/drain\n", (unsigned long)s.fuse_us_avg,
                (unsigned long)s.fuse_us_max);
  Serial.printf("q            %.4f %.4f %.4f %.4f  rest=%d still=%.1fs\n", s.q[0], s.q[1], s.q[2], s.q[3], s.at_rest,
                s.still_s);
  Serial.printf("gyro bias    %.3f %.3f %.3f dps (%s)  vqf residual %.3f %.3f %.3f dps\n", s.bias[0], s.bias[1],
                s.bias[2], s.bias_valid ? "valid" : "none", s.vqf_bias[0], s.vqf_bias[1], s.vqf_bias[2]);
  const node::CalData& c = g_pipe.cal();  // read-only peek; values may be mid-update (diagnostic)
  Serial.printf("accel cal    %s bias %.4f %.4f %.4f g scale %.4f %.4f %.4f\n", c.has_accel ? "yes" : "no",
                c.acc_bias[0], c.acc_bias[1], c.acc_bias[2], c.acc_scale[0], c.acc_scale[1], c.acc_scale[2]);
  Serial.printf("gyro scale   %s %.4f %.4f %.4f   temp table bins=%d\n", c.has_gyro_scale ? "yes" : "no",
                c.gyr_scale[0], c.gyr_scale[1], c.gyr_scale[2], c.table.populated());
  Serial.printf("sync         %s skew=%.2f ppm jitter=%.1f us last_res=%.1f us acc=%lu rej=%lu resets=%lu timeouts=%lu\n",
                m.synced ? "SYNCED" : (m.valid ? "acquiring" : "no beacons"), s.skew_ppm, s.sync_stats.jitter_us,
                s.sync_stats.last_residual_us, (unsigned long)s.sync_stats.accepted,
                (unsigned long)s.sync_stats.rejected, (unsigned long)s.sync_stats.resets,
                (unsigned long)s.sync_stats.timeouts);
  Serial.printf("rx ts delta  min %ld max %ld us (esp_timer - rx_ctrl.timestamp, diagnostic)\n",
                (long)s.rx_ts_delta_min, (long)s.rx_ts_delta_max);
  Serial.printf("radio        tx_ok=%lu tx_err=%lu stale=%lu off_slot=%lu beacons=%lu bad=%lu rate_api=%s\n",
                (unsigned long)r.tx_ok, (unsigned long)r.tx_err, (unsigned long)r.tx_skipped_stale,
                (unsigned long)r.tx_skipped_slot, (unsigned long)r.beacons_rx, (unsigned long)r.beacons_bad,
                r.rate_api_ok ? "peer_rate_config" : "FALLBACK");
  Serial.printf("status bits  0x%02X\n", s.status_bits);
}

static void handle(char* line) {
  char* argv[4] = {};
  int argc = 0;
  for (char* tok = strtok(line, " \t"); tok && argc < 4; tok = strtok(nullptr, " \t")) argv[argc++] = tok;
  if (argc == 0) return;

  if (!strcmp(argv[0], "id") && argc == 2) {
    const long v = strtol(argv[1], nullptr, 10);
    if (v < 0 || v >= mocap::N_SEG) {
      Serial.println("id must be 0..14");
      return;
    }
    g_settings.node_id = static_cast<uint8_t>(v);
    g_node_id = g_settings.node_id;
    Serial.printf("node id = %ld %s\n", v, storage_save_settings() ? "(saved)" : "(NVS save FAILED)");
  } else if (!strcmp(argv[0], "cal") && argc >= 2) {
    if (!strcmp(argv[1], "accel")) {
      send_cmd(Command::AccelCal);
    } else if (!strcmp(argv[1], "gyroscale")) {
      const long n = argc >= 3 ? strtol(argv[2], nullptr, 10) : 0;
      send_cmd(Command::GyroScaleCal, static_cast<int16_t>(n > 0 && n < 50 ? n : 0));
    } else if (!strcmp(argv[1], "clear")) {
      send_cmd(Command::ClearCal);
    } else if (!strcmp(argv[1], "abort")) {
      send_cmd(Command::AbortCal);
      Serial.println("calibration aborted");
    } else {
      help();
    }
  } else if (!strcmp(argv[0], "status")) {
    print_status();
  } else if (!strcmp(argv[0], "stream") && argc == 2) {
    s_stream = !strcmp(argv[1], "on");
    Serial.printf("stream %s\n", s_stream ? "on" : "off");
  } else if (!strcmp(argv[0], "chan") && argc == 2) {
    const long v = strtol(argv[1], nullptr, 10);
    if (v < 1 || v > 13) {
      Serial.println("channel must be 1..13");
      return;
    }
    g_settings.channel = static_cast<uint8_t>(v);
    Serial.printf("channel = %ld %s; reboot to apply\n", v, storage_save_settings() ? "(saved)" : "(NVS save FAILED)");
  } else if (!strcmp(argv[0], "batt_div") && argc == 2) {
    const float v = strtof(argv[1], nullptr);
    if (!(v > 0.5f && v < 10.f)) {
      Serial.println("ratio must be 0.5..10");
      return;
    }
    g_settings.batt_div = v;
    Serial.printf("batt_div = %.4f %s\n", v, storage_save_settings() ? "(saved)" : "(NVS save FAILED)");
  } else if (!strcmp(argv[0], "reboot")) {
    Serial.flush();
    ESP.restart();
  } else {
    help();
  }
}

void console_poll() {
  while (Serial.available()) {
    const int c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (s_len) {
        s_line[s_len] = 0;
        handle(s_line);
        s_len = 0;
      }
    } else if (s_len < sizeof(s_line) - 1) {
      s_line[s_len++] = static_cast<char>(c);
    }
  }
}

void console_drain_events() {
  node::CalEvent e;
  while (g_pipe.events().pop(&e)) {
    switch (e.code) {
      case node::CalEvent::AcalStart:
        Serial.println("ACCEL CAL: place the node still on each of its 6 faces (any order), ~2 s each.");
        break;
      case node::CalEvent::AcalFace:
        Serial.printf("ACCEL CAL: captured %s up (%d/6): %.4f %.4f %.4f g -- now turn to another face\n", kFace[e.a],
                      e.b, e.v[0], e.v[1], e.v[2]);
        break;
      case node::CalEvent::AcalDone:
        Serial.printf("ACCEL CAL done: bias %.4f %.4f %.4f g, scale %.4f %.4f %.4f (saved)\n", e.v[0], e.v[1], e.v[2],
                      e.w[0], e.w[1], e.w[2]);
        break;
      case node::CalEvent::AcalFail:
        Serial.printf("ACCEL CAL FAILED: %s\n", e.text ? e.text : "");
        break;
      case node::CalEvent::GscalStart:
        Serial.printf("GYRO SCALE CAL: %d turns per axis. Put the node on a flat surface against a reference edge and "
                      "hold still...\n",
                      e.a);
        break;
      case node::CalEvent::GscalRotate:
        Serial.printf("GYRO SCALE CAL: now rotate exactly %d full turns about the %s axis, return to the reference "
                      "position and hold still\n",
                      e.b, kAxis[e.a]);
        break;
      case node::CalEvent::GscalRotating:
        Serial.printf("GYRO SCALE CAL: rotation about %s detected, integrating...\n", kAxis[e.a]);
        break;
      case node::CalEvent::GscalAxisDone:
        Serial.printf("GYRO SCALE CAL: %s scale %.5f (measured %.1f deg)\n", kAxis[e.a], e.v[0], e.v[1]);
        break;
      case node::CalEvent::GscalDone:
        Serial.printf("GYRO SCALE CAL done: %.5f %.5f %.5f (saved)\n", e.v[0], e.v[1], e.v[2]);
        break;
      case node::CalEvent::GscalFail:
        Serial.printf("GYRO SCALE CAL FAILED on %s: %s. Run `cal gyroscale` again.\n", kAxis[e.a], e.text ? e.text : "");
        break;
      case node::CalEvent::BiasLearned:
        if (s_stream) break;  // keep the stream clean
        Serial.printf("gyro bias learned at %.1f C: %.3f %.3f %.3f dps\n", e.w[0], e.v[0], e.v[1], e.v[2]);
        break;
      case node::CalEvent::CalCleared:
        Serial.println("calibration cleared (saved)");
        break;
    }
  }
}

void console_stream_tick() {
  static uint32_t next = 0;
  if (!s_stream) return;
  const uint32_t ms = millis();
  if (static_cast<int32_t>(ms - next) < 0) return;
  next = ms + 20;
  float q[4];
  bool rest;
  portENTER_CRITICAL(&g_mux);
  memcpy(q, g_q_live, sizeof q);
  rest = g_rest_live;
  portEXIT_CRITICAL(&g_mux);
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  const float yaw = atan2f(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) * 57.2957795f;
  float sp = 2 * (w * y - z * x);
  sp = sp > 1 ? 1 : (sp < -1 ? -1 : sp);
  const float pitch = asinf(sp) * 57.2957795f;
  const float roll = atan2f(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)) * 57.2957795f;
  Serial.printf("q %.5f %.5f %.5f %.5f ypr %.2f %.2f %.2f rest %d\n", w, x, y, z, yaw, pitch, roll, rest ? 1 : 0);
}

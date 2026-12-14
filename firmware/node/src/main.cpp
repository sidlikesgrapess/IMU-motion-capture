// IMU mocap suit -- sensor node (SPEC 6).
// ESP32 DevKit V1 + MPU6050. See docs/firmware.md for wiring, provisioning and LED codes.
#include <Arduino.h>
#include <esp_timer.h>

#include <string.h>

#include "app.h"
#include "crc16.h"
#include "imu_clock.h"
#include "led_pattern.h"
#include "mpu6050.h"
#include "node_config.h"
#include "node_health.h"

// ---- shared state -----------------------------------------------------------------------------
portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;
node::TimeSyncModel g_sync;
node::SampleRing g_ring;
NodeStatus g_status;
std::atomic<uint8_t> g_node_id{mocap::NODE_ID_INVALID};
std::atomic<uint8_t> g_status_bits{0};
std::atomic<uint8_t> g_batt_code{0};
std::atomic<int8_t> g_temp_c{0};
std::atomic<bool> g_imu_ok{false};
std::atomic<bool> g_booting{true};
mocap::SpscRing<BeaconRx, 8> g_beacons;
mocap::SpscRing<Command, 8> g_cmds;
node::NodePipeline g_pipe;
float g_q_live[4] = {1, 0, 0, 0};
bool g_rest_live = false;
node::CalData g_cal_save;
std::atomic<bool> g_cal_save_pending{false};
static std::atomic<bool> s_cal_save_failed{false};  // loop() -> IMU task: NVS write failed, retry

// ---- IMU interrupt ------------------------------------------------------------------------------
static portMUX_TYPE s_isr_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile int64_t s_int_t = 0;
static volatile uint32_t s_int_cnt = 0;
static TaskHandle_t s_imu_task = nullptr;

static void ARDUINO_ISR_ATTR onImuInt() {
  const int64_t t = esp_timer_get_time();
  portENTER_CRITICAL_ISR(&s_isr_mux);
  s_int_t = t;
  s_int_cnt = s_int_cnt + 1;
  portEXIT_CRITICAL_ISR(&s_isr_mux);
  BaseType_t woken = pdFALSE;
  if (s_imu_task) vTaskNotifyGiveFromISR(s_imu_task, &woken);
  portYIELD_FROM_ISR(woken);
}

static void int_snapshot(uint32_t* cnt, int64_t* t) {
  portENTER_CRITICAL(&s_isr_mux);
  *cnt = s_int_cnt;
  *t = s_int_t;
  portEXIT_CRITICAL(&s_isr_mux);
}

// ---- sample sink (called inside g_pipe.process, IMU task) ---------------------------------------
static void on_sample(void*, uint16_t seq, const mocap::SampleRecord& rec) {
  portENTER_CRITICAL(&g_mux);
  g_ring.push(seq, rec);
  portEXIT_CRITICAL(&g_mux);
}

// ---- IMU task ---------------------------------------------------------------------------------
static Mpu6050 s_imu;

static float measure_imu_period_us() {
  // Count data-ready interrupts for ~1 s against the (crystal) esp_timer.
  uint32_t c0, c1;
  int64_t t0, t1;
  int_snapshot(&c0, &t0);
  vTaskDelay(pdMS_TO_TICKS(1000));
  int_snapshot(&c1, &t1);
  const uint32_t dn = c1 - c0;
  if (dn < 400 || dn > 600 || t1 <= t0) return node::IMU_NOMINAL_TS_US;  // INT not wired?
  return static_cast<float>(t1 - t0) / static_cast<float>(dn);
}

static void imu_task(void* arg) {
  node::CalData* boot_cal = static_cast<node::CalData*>(arg);
  node::TimeSync sync;
  node::ImuClock clock(node::IMU_NOMINAL_TS_US);
  static ImuRawSample buf[32];
  int64_t ts[32];
  uint32_t overflows = 0, fifo_errors = 0;
  uint32_t fuse_max = 0;
  uint64_t fuse_sum = 0;
  uint32_t fuse_n = 0;
  int32_t dmin = INT32_MAX, dmax = INT32_MIN;
  int64_t next_slow = 0;
  node::CalSaveGate save_gate;
  node::I2cHealth i2c;

  pinMode(Mpu6050::PIN_INT, INPUT);
  attachInterrupt(digitalPinToInterrupt(Mpu6050::PIN_INT), onImuInt, RISING);

  while (!s_imu.begin()) {
    g_imu_ok = false;
    g_booting = false;
    Serial.printf("IMU not found / config failed (WHO_AM_I=0x%02X), retrying\n", s_imu.whoAmI());
    s_imu.recoverBus();
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
  const float ts_us = measure_imu_period_us();
  s_imu.resetFifo();
  clock.setPeriod(ts_us);
  clock.resetPhase();
  g_pipe.begin(*boot_cal, ts_us, on_sample, nullptr);
  save_gate.saved_crc = mocap::crc16(&g_pipe.cal(), offsetof(node::CalData, rest_bias));
  g_imu_ok = true;
  g_booting = false;
  Serial.printf("IMU %s (0x%02X) ok, sample period %.2f us\n", s_imu.name(), s_imu.whoAmI(), ts_us);

  for (;;) {
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));
    const int64_t now = esp_timer_get_time();

    // ---- time sync ----
    BeaconRx b;
    while (g_beacons.pop(&b)) {
      sync.onBeacon(b.t_rx_local, b.t_remote);
      if (b.rx_ts_delta < dmin) dmin = b.rx_ts_delta;
      if (b.rx_ts_delta > dmax) dmax = b.rx_ts_delta;
    }
    sync.poll(now);
    const node::TimeSyncModel model = sync.model();
    portENTER_CRITICAL(&g_mux);
    g_sync = model;
    if (!model.synced) g_ring.clear();  // never transmit samples from a stale time base
    portEXIT_CRITICAL(&g_mux);

    // ---- console commands ----
    Command cmd;
    while (g_cmds.pop(&cmd)) {
      switch (cmd.code) {
        case Command::AccelCal: g_pipe.startAccelCal(); break;
        case Command::GyroScaleCal: g_pipe.startGyroScaleCal(cmd.arg); break;
        case Command::ClearCal: g_pipe.clearCal(); break;
        case Command::AbortCal: g_pipe.abortCal(); break;
      }
    }

    // ---- stuck I2C bus: free the bus and re-init the sensor, rate-limited ----
    const uint32_t now_ms = millis();
    if (i2c.recoverDue(now_ms)) {
      i2c.onRecoverAttempt(now_ms);
      s_imu.recoverBus();
      if (s_imu.begin()) {
        i2c.streak = 0;
        clock.resetPhase();
        g_pipe.resetGrid();
        g_imu_ok = true;
        Serial.println("IMU recovered after I2C failure");
      }
    }

    // ---- FIFO ----
    uint32_t c1, c2;
    int64_t t1, t2;
    int n = 0, rem = 0;
    IImu::FifoStatus st = IImu::FifoStatus::Ok;
    int_snapshot(&c1, &t1);
    if (g_imu_ok) {
      st = s_imu.readFifo(buf, 32, &n, &rem);
      i2c.onResult(st != IImu::FifoStatus::Error);
      if (i2c.lost()) {
        g_imu_ok = false;
        i2c.onRecoverAttempt(now_ms);
        Serial.println("IMU lost: repeated I2C failures");
      }
    }
    int_snapshot(&c2, &t2);
    if (st == IImu::FifoStatus::Overflow) {
      overflows++;
      clock.resetPhase();
      g_pipe.resetGrid();
    } else if (st == IImu::FifoStatus::Error) {
      fifo_errors++;
      clock.resetPhase();
      g_pipe.resetGrid();
    }
    if (n > 0) {
      const uint32_t t_fuse0 = static_cast<uint32_t>(esp_timer_get_time());
      // Newest drained sample <-> most recent INT. If an INT fired during the read we cannot tell
      // whether the FIFO count included it: the ImuClock PLL picks the consistent candidate.
      int64_t t_int = t1;
      if (c1 != c2) t_int = t2;
      const int64_t t_meas = t_int - static_cast<int64_t>(rem * clock.period());
      if (c1 != c2) {
        // try the earlier candidate if the later one is inconsistent
        node::ImuClock probe = clock;
        int64_t tmp[32];
        if (!probe.assign(n, t_meas, tmp)) {
          const int64_t alt = t1 - static_cast<int64_t>(rem * clock.period());
          clock.assign(n, alt, ts);
        } else {
          clock = probe;
          memcpy(ts, tmp, sizeof(int64_t) * n);
        }
      } else {
        clock.assign(n, t_meas, ts);
      }
      for (int i = 0; i < n; ++i) g_pipe.process(buf[i].acc, buf[i].gyr, ts[i], model);
      float ql[4];
      g_pipe.quat(ql);
      const bool rest = g_pipe.atRest();
      portENTER_CRITICAL(&g_mux);
      memcpy(g_q_live, ql, sizeof ql);
      g_rest_live = rest;
      portEXIT_CRITICAL(&g_mux);
      const uint32_t dt = static_cast<uint32_t>(esp_timer_get_time()) - t_fuse0;
      if (dt > fuse_max) fuse_max = dt;
      fuse_sum += dt;
      fuse_n += static_cast<uint32_t>(n);
    }

    // ---- 10 Hz housekeeping ----
    if (now >= next_slow) {
      next_slow = now + 100000;
      float tc;
      if (g_imu_ok && s_imu.readTemperature(&tc)) {
        g_pipe.setTemperature(tc);
        g_temp_c = static_cast<int8_t>(lrintf(constrain(tc, -128.f, 127.f)));
      }
      if (g_imu_ok && s_imu.checkOverflowFlag()) {  // sticky flag: overflow we did not see via the count
        overflows++;
        s_imu.resetFifo();
        clock.resetPhase();
        g_pipe.resetGrid();
      }
      g_status_bits = g_pipe.statusBits(model.synced);

      NodeStatus s;
      s.who_am_i = s_imu.whoAmI();
      s.imu_ts_us = clock.period();
      s.temp_c = g_pipe.temperature();
      g_pipe.quat(s.q);
      memcpy(s.bias, g_pipe.gyroBias(), sizeof s.bias);
      g_pipe.vqfBias(s.vqf_bias);
      s.bias_valid = g_pipe.biasValid();
      s.at_rest = g_pipe.atRest();
      s.still_s = g_pipe.stillTime();
      s.calibrating = g_pipe.calibrating();
      s.status_bits = g_status_bits;
      s.samples = g_pipe.samples();
      s.emitted = g_pipe.emitted();
      s.fifo_overflows = overflows;
      s.fifo_errors = fifo_errors + s_imu.i2cErrors();
      s.clock_anomalies = clock.anomalies();
      s.fuse_us_max = fuse_max;
      s.fuse_us_avg = fuse_n ? static_cast<uint32_t>(fuse_sum / fuse_n) : 0;
      s.sync_stats = sync.stats();
      s.skew_ppm = model.skew * 1e6f;
      s.rx_ts_delta_min = dmin;
      s.rx_ts_delta_max = dmax;
      fuse_max = 0;
      fuse_sum = 0;
      fuse_n = 0;
      portENTER_CRITICAL(&g_mux);
      g_status = s;
      portEXIT_CRITICAL(&g_mux);

      // ---- calibration persistence (written by loopTask) ----
      if (s_cal_save_failed.exchange(false)) {  // keep the data dirty until a save succeeds
        g_pipe.markDirty();
        save_gate.onFailed(now_ms);
      }
      if (!g_cal_save_pending.load()) {
        const uint16_t imp = mocap::crc16(&g_pipe.cal(), offsetof(node::CalData, rest_bias));
        // explicit calibrations (and the first learned bias) are saved at once; later bias updates at
        // most every 2 minutes (flash wear)
        if (save_gate.due(g_pipe.dirty(), imp, now_ms)) {
          g_cal_save = g_pipe.cal();
          g_cal_save_pending = true;
          g_pipe.clearDirty();
          save_gate.onQueued(imp, now_ms);
        }
      }
    }
  }
}

// ---- Arduino entry points ---------------------------------------------------------------------
static node::CalData s_boot_cal;

void setup() {
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_LED, HIGH);  // booting
  Serial.begin(115200);
  delay(50);
  Serial.println();
  Serial.println("mocap node fw " __DATE__ " " __TIME__);

  analogReadResolution(12);
  analogSetPinAttenuation(PIN_BATT, ADC_11db);

  storage_begin();
  g_node_id = g_settings.node_id;
  if (!storage_load_cal(&s_boot_cal)) {
    s_boot_cal.setDefaults();
    Serial.println("no calibration in NVS: defaults");
  }
  Serial.printf("node_id=%u channel=%u batt_div=%.3f\n", g_settings.node_id, g_settings.channel, g_settings.batt_div);

  if (!radio_begin(g_settings.channel)) Serial.println("radio init FAILED");

  xTaskCreatePinnedToCore(imu_task, "imu", 8192, &s_boot_cal, 10, &s_imu_task, 1);
  radio_start_tdma();
}

void loop() {
  static uint32_t next_batt = 0, next_led = 0;
  static float vbatt = 0.f;
  const uint32_t ms = millis();

  console_poll();
  console_drain_events();
  console_stream_tick();

  if (g_cal_save_pending.load()) {
    node::CalData c = g_cal_save;  // IMU task does not touch g_cal_save while pending
    g_cal_save_pending = false;
    if (!storage_save_cal(c)) {
      s_cal_save_failed = true;
      Serial.println("NVS: calibration save FAILED");
    }
  }

  if (static_cast<int32_t>(ms - next_batt) >= 0) {
    next_batt = ms + 1000;
    vbatt = battery_volts();
    const float code = vbatt * 1000.f / mocap::BATT_LSB_MV;
    g_batt_code = static_cast<uint8_t>(code > 255.f ? 255 : (code < 0.f ? 0 : lrintf(code)));
  }

  if (static_cast<int32_t>(ms - next_led) >= 0) {
    next_led = ms + 10;
    bool calibrating, synced;
    portENTER_CRITICAL(&g_mux);
    calibrating = g_status.calibrating;
    synced = g_sync.synced;
    portEXIT_CRITICAL(&g_mux);
    const bool low = vbatt > node::BATT_PRESENT_MIN_V && vbatt < node::BATT_LOW_V;
    const node::LedState s = node::led_select(g_booting.load(), g_imu_ok.load(), calibrating,
                                              g_node_id.load() < mocap::N_SEG, low, synced);
    digitalWrite(PIN_LED, node::led_on(s, ms) ? HIGH : LOW);
  }
  vTaskDelay(1);
}

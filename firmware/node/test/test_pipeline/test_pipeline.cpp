// Node pipeline (VQF 500 Hz, calibration, rest/bias learning, synced grid) + calibration math +
// sample ring / frame redundancy + LED patterns. Synthetic MPU6050 data.
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unity.h>

#include "calib.h"
#include "led_pattern.h"
#include "mocap_frames.h"
#include "node_config.h"
#include "node_health.h"
#include "node_pipeline.h"
#include "sample_ring.h"

using namespace node;

void setUp() {}
void tearDown() {}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  double uni() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (s >> 11) * (1.0 / 9007199254740992.0);
  }
  double gauss() {  // Box-Muller
    const double u1 = uni() + 1e-12, u2 = uni();
    return sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2);
  }
};

// Collects emitted samples.
struct Sink {
  static constexpr int N = 4000;
  uint16_t seq[N];
  mocap::SampleRecord rec[N];
  int n = 0;
  static void fn(void* ctx, uint16_t s, const mocap::SampleRecord& r) {
    Sink* k = static_cast<Sink*>(ctx);
    if (k->n < N) {
      k->seq[k->n] = s;
      k->rec[k->n] = r;
      k->n++;
    }
  }
};

// Synthetic sensor: true angular rate w (dps, sensor frame) and gravity direction in the sensor frame.
struct SimImu {
  float gyro_bias[3] = {1.5f, -2.0f, 0.7f};  // dps
  float gyro_scale[3] = {1.0f, 1.0f, 1.0f};  // true scale error
  float acc_bias[3] = {0, 0, 0};             // g
  float acc_scale[3] = {1, 1, 1};
  double noise_g = 0.004, noise_dps = 0.05;
  Rng rng{1};
  void raw(const float w_dps[3], const float a_g[3], int16_t acc[3], int16_t gyr[3]) {
    for (int k = 0; k < 3; ++k) {
      const double g = (w_dps[k] * gyro_scale[k] + gyro_bias[k] + noise_dps * rng.gauss()) * 16.4;
      const double a = (a_g[k] * acc_scale[k] + acc_bias[k] + noise_g * rng.gauss()) * 2048.0;
      gyr[k] = static_cast<int16_t>(lround(fmax(-32768, fmin(32767, g))));
      acc[k] = static_cast<int16_t>(lround(fmax(-32768, fmin(32767, a))));
    }
  }
};

static TimeSyncModel synced_model(int64_t off) {
  TimeSyncModel m;
  m.valid = m.synced = true;
  m.t_ref = 0;
  m.off_ref = off;
  m.skew = 0;
  return m;
}

static NodePipeline g_p;  // VQF state is large-ish: keep it off the stack
static Sink g_sink;

static float yaw_deg(const float q[4]) {
  return atan2f(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3])) * 57.29578f;
}

static void test_q14_and_helpers() {
  TEST_ASSERT_EQUAL_INT16(16384, to_q14(1.0f));
  TEST_ASSERT_EQUAL_INT16(-16384, to_q14(-1.0f));
  TEST_ASSERT_EQUAL_INT16(8192, to_q14(0.5f));
  TEST_ASSERT_EQUAL_INT16(32767, sat_i16(1e9f));
  TEST_ASSERT_EQUAL_INT16(-32768, sat_i16(-1e9f));
  const float q0[4] = {1, 0, 0, 0};
  const float w[3] = {0, 0, 1.5707963f};  // 90 dps about z for 1 s
  float q1[4];
  quat_integrate(q0, w, 1.0f, q1);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.7071068f, q1[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.7071068f, q1[3]);
}

static void test_static_bias_learning_and_grid() {
  CalData cal;
  cal.setDefaults();
  g_sink.n = 0;
  g_p.begin(cal, 2000.0f, Sink::fn, &g_sink);
  g_p.setTemperature(30.0f);
  SimImu imu;
  const TimeSyncModel m = synced_model(10000000000LL + 3333);  // remote = local + 1e10 + 3333
  const float w0[3] = {0, 0, 0};
  const float a_up[3] = {0, 0, 1};
  int16_t a[3], g[3];
  int64_t t = 1000000;
  for (int i = 0; i < 5 * 500; ++i) {  // 5 s at rest
    imu.raw(w0, a_up, a, g);
    t += 2000;
    g_p.process(a, g, t, m);
  }
  TEST_ASSERT_TRUE(g_p.atRest());
  TEST_ASSERT_TRUE(g_p.biasValid());
  TEST_ASSERT_TRUE(g_p.dirty());
  TEST_ASSERT_EQUAL(1, g_p.cal().has_rest_bias);
  for (int k = 0; k < 3; ++k) TEST_ASSERT_FLOAT_WITHIN(0.02f, imu.gyro_bias[k], g_p.gyroBias()[k]);
  TEST_ASSERT_EQUAL(1, g_p.cal().table.populated());
  TEST_ASSERT_TRUE(g_p.statusBits(true) & mocap::ST_GYRO_BIAS_VALID);

  // grid: ~10 ms spacing, t on multiples of 10000, seq = t/10000 low 16 bits, consecutive
  TEST_ASSERT_TRUE(g_sink.n > 480);
  for (int i = 1; i < g_sink.n; ++i) {
    // 10 ms apart (u32 field = low 32 bits of the 64-bit grid instant, so compare differences)
    TEST_ASSERT_EQUAL_UINT32(10000u, static_cast<uint32_t>(g_sink.rec[i].t_us - g_sink.rec[i - 1].t_us));
    TEST_ASSERT_EQUAL_UINT16(static_cast<uint16_t>(g_sink.seq[i - 1] + 1), g_sink.seq[i]);
  }
  // remote instant of a record: local + 1e10 + 3333 - group delay; the grid uses the 64-bit value
  const int64_t remote_last = static_cast<int64_t>(t) - IMU_GROUP_DELAY_US + 10000000000LL + 3333;
  const int64_t grid_last = (remote_last / 10000) * 10000;
  TEST_ASSERT_EQUAL_UINT16(static_cast<uint16_t>((grid_last / 10000) & 0xFFFF), g_sink.seq[g_sink.n - 1]);
  TEST_ASSERT_EQUAL_UINT32(static_cast<uint32_t>(grid_last), g_sink.rec[g_sink.n - 1].t_us);

  // a late record: acc ~ +1000 mg on z, gyro ~ 0 after bias learning, at_rest flag, unit quaternion
  const mocap::SampleRecord& r = g_sink.rec[g_sink.n - 1];
  TEST_ASSERT_INT_WITHIN(15, 1000, r.acc[2]);
  TEST_ASSERT_INT_WITHIN(15, 0, r.acc[0]);
  for (int k = 0; k < 3; ++k) TEST_ASSERT_INT_WITHIN(3, 0, r.gyr[k]);  // < 0.3 dps
  TEST_ASSERT_TRUE(r.flags & mocap::FL_AT_REST);
  TEST_ASSERT_FALSE(r.flags & (mocap::FL_ACC_SAT | mocap::FL_GYR_SAT));
  double n2 = 0;
  for (int k = 0; k < 4; ++k) n2 += (r.q[k] / 16384.0) * (r.q[k] / 16384.0);
  TEST_ASSERT_FLOAT_WITHIN(0.002, 1.0, sqrt(n2));
}

static void test_rotation_90deg_and_saturation() {
  // Reuses the learned bias from the previous test's calibration copy.
  CalData cal = g_p.cal();
  g_sink.n = 0;
  g_p.begin(cal, 2000.0f, Sink::fn, &g_sink);
  g_p.setTemperature(30.0f);
  SimImu imu;
  const TimeSyncModel m = synced_model(5000000);
  const float a_up[3] = {0, 0, 1};
  const float w0[3] = {0, 0, 0};
  int16_t a[3], g[3];
  int64_t t = 2000000;
  for (int i = 0; i < 500; ++i) {
    imu.raw(w0, a_up, a, g);
    g_p.process(a, g, t += 2000, m);
  }
  float q0[4];
  g_p.quat(q0);
  // 90 deg about z in 1 s (90 dps), then 1 s still
  const float wz[3] = {0, 0, 90};
  for (int i = 0; i < 500; ++i) {
    imu.raw(wz, a_up, a, g);
    g_p.process(a, g, t += 2000, m);
  }
  for (int i = 0; i < 500; ++i) {
    imu.raw(w0, a_up, a, g);
    g_p.process(a, g, t += 2000, m);
  }
  float q1[4];
  g_p.quat(q1);
  float dyaw = yaw_deg(q1) - yaw_deg(q0);
  if (dyaw > 180) dyaw -= 360;
  if (dyaw < -180) dyaw += 360;
  printf("90 deg turn reads %.3f deg\n", dyaw);
  TEST_ASSERT_FLOAT_WITHIN(1.0f, 90.0f, dyaw);

  // a mid-rotation record reports ~900 (0.1 dps) about z
  bool found = false;
  for (int i = 0; i < g_sink.n; ++i)
    if (g_sink.rec[i].gyr[2] > 880 && g_sink.rec[i].gyr[2] < 920) found = true;
  TEST_ASSERT_TRUE(found);

  // saturation: a 2100 dps spike sets the gyro saturation flag of that interval
  const int before = g_sink.n;
  const float wsat[3] = {2100, 0, 0};
  imu.raw(wsat, a_up, a, g);
  g_p.process(a, g, t += 2000, m);
  for (int i = 0; i < 30; ++i) {
    imu.raw(w0, a_up, a, g);
    g_p.process(a, g, t += 2000, m);
  }
  bool sat = false;
  for (int i = before; i < g_sink.n; ++i) sat |= (g_sink.rec[i].flags & mocap::FL_GYR_SAT) != 0;
  TEST_ASSERT_TRUE(sat);
}

static void test_unsynced_produces_nothing() {
  CalData cal;
  cal.setDefaults();
  g_sink.n = 0;
  g_p.begin(cal, 2000.0f, Sink::fn, &g_sink);
  TimeSyncModel m;  // not synced
  SimImu imu;
  const float w0[3] = {0, 0, 0}, a_up[3] = {0, 0, 1};
  int16_t a[3], g[3];
  int64_t t = 0;
  for (int i = 0; i < 500; ++i) {
    imu.raw(w0, a_up, a, g);
    g_p.process(a, g, t += 2000, m);
  }
  TEST_ASSERT_EQUAL(0, g_sink.n);
}

static void place_still(SimImu& imu, const float a_g[3], int64_t& t, const TimeSyncModel& m, int samples) {
  const float w0[3] = {0, 0, 0};
  int16_t a[3], g[3];
  for (int i = 0; i < samples; ++i) {
    imu.raw(w0, a_g, a, g);
    g_p.process(a, g, t += 2000, m);
  }
}

static void test_accel_six_position_procedure() {
  CalData cal;
  cal.setDefaults();
  g_sink.n = 0;
  g_p.begin(cal, 2000.0f, Sink::fn, &g_sink);
  SimImu imu;
  imu.acc_bias[0] = 0.03f;
  imu.acc_bias[1] = -0.05f;
  imu.acc_bias[2] = 0.02f;
  imu.acc_scale[0] = 1.02f;
  imu.acc_scale[1] = 0.97f;
  imu.acc_scale[2] = 1.01f;
  TimeSyncModel m;  // calibration works unsynced
  int64_t t = 0;
  g_p.startAccelCal();
  const float faces[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  const float tumble[3] = {0.5f, 0.5f, 0.7f};
  for (int f = 0; f < 6; ++f) {
    place_still(imu, faces[f], t, m, 1000);  // 2 s still
    // move: rotate (gyro) while tumbling
    const float w[3] = {200, 0, 0};
    int16_t a[3], g[3];
    for (int i = 0; i < 100; ++i) {
      imu.raw(w, tumble, a, g);
      g_p.process(a, g, t += 2000, m);
    }
  }
  const CalData& c = g_p.cal();
  TEST_ASSERT_EQUAL(1, c.has_accel);
  for (int k = 0; k < 3; ++k) {
    TEST_ASSERT_FLOAT_WITHIN(0.002f, imu.acc_bias[k], c.acc_bias[k]);
    TEST_ASSERT_FLOAT_WITHIN(0.002f, 1.0f / imu.acc_scale[k], c.acc_scale[k]);
  }
  // events: start, 6 faces, done
  int faces_ev = 0, done_ev = 0;
  CalEvent e;
  while (g_p.events().pop(&e)) {
    faces_ev += e.code == CalEvent::AcalFace;
    done_ev += e.code == CalEvent::AcalDone;
  }
  TEST_ASSERT_EQUAL(6, faces_ev);
  TEST_ASSERT_EQUAL(1, done_ev);
  TEST_ASSERT_TRUE(c.valid());
}

static void test_gyro_scale_procedure() {
  CalData cal;
  cal.setDefaults();
  g_p.begin(cal, 2000.0f, Sink::fn, &g_sink);
  SimImu imu;
  imu.gyro_scale[0] = 1.03f;
  imu.gyro_scale[1] = 0.98f;
  imu.gyro_scale[2] = 1.015f;
  TimeSyncModel m;
  int64_t t = 0;
  const int turns = 3;
  g_p.startGyroScaleCal(turns);
  const float up[3] = {0, 0, 1};
  place_still(imu, up, t, m, 1000);
  for (int axis = 0; axis < 3; ++axis) {
    // N turns at 360 dps -> N seconds, with a speed profile (ramp up/down)
    const int samples = turns * 500;
    int16_t a[3], g[3];
    double total = 0;
    for (int i = 0; i < samples; ++i) {
      const double ph = (i + 0.5) / samples;
      const double w = 360.0 * turns * (M_PI / 2) * sin(M_PI * ph) / 1.0 / turns;  // integrates to 360 N over N s
      float wv[3] = {0, 0, 0};
      wv[axis] = static_cast<float>(w);
      total += w * 0.002;
      imu.raw(wv, up, a, g);  // gravity direction kept fixed (simplification, accel not used here)
      g_p.process(a, g, t += 2000, m);
    }
    TEST_ASSERT_FLOAT_WITHIN(1.0, 360.0 * turns, total);
    place_still(imu, up, t, m, 1000);
  }
  CalEvent e;
  bool done = false;
  while (g_p.events().pop(&e)) {
    if (e.code == CalEvent::GscalFail) printf("gscal fail: %s\n", e.text);
    done |= e.code == CalEvent::GscalDone;
  }
  TEST_ASSERT_TRUE(done);
  const CalData& c = g_p.cal();
  TEST_ASSERT_EQUAL(1, c.has_gyro_scale);
  for (int k = 0; k < 3; ++k) TEST_ASSERT_FLOAT_WITHIN(0.002f, 1.0f / imu.gyro_scale[k], c.gyr_scale[k]);
}

// Regression: still_s is updated per 10 ms block, so on the samples right after a sudden start it is
// still stale (>= 1 s). That must not be mistaken for "rotation finished" (-> bogus scale failure).
static void test_gyro_scale_stale_still_time_after_sudden_start() {
  GyroScaleCal c;
  c.start(1);
  const float zero[3] = {0, 0, 0}, spin[3] = {200, 0, 0};
  TEST_ASSERT_TRUE(c.feed(zero, 0.002f, 1.5f, zero));  // WaitStill -> WaitMotion
  TEST_ASSERT_TRUE(c.feed(spin, 0.002f, 1.5f, zero));  // motion detected -> Rotating
  TEST_ASSERT_FALSE(c.feed(spin, 0.002f, 1.5f, zero));  // stale still_s: keep integrating
  TEST_ASSERT_TRUE(c.phase() == GyroScaleCal::Phase::Rotating);
}

static void test_temp_table() {
  GyroTempTable t;
  t.clear();
  float out[3];
  TEST_ASSERT_FALSE(t.eval(25, out));
  const float b20[3] = {1, 2, 3}, b30[3] = {2, 4, 6};
  TEST_ASSERT_TRUE(t.update(21.0f, b20));  // bin [20,22) centre 21
  TEST_ASSERT_TRUE(t.update(31.0f, b30));  // bin [30,32) centre 31
  TEST_ASSERT_FALSE(t.update(80.0f, b30));
  TEST_ASSERT_EQUAL(2, t.populated());
  TEST_ASSERT_TRUE(t.eval(26.0f, out));  // halfway
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.5f, out[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 4.5f, out[2]);
  t.eval(10.0f, out);  // constant extrapolation
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 1.0f, out[0]);
  t.eval(50.0f, out);
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 2.0f, out[0]);
  // EWMA
  const float b20b[3] = {3, 2, 3};
  t.update(20.5f, b20b);
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 2.0f, t.bin(GyroTempTable::binOf(21.0f)).b[0]);

  // CalData combination: table shape anchored on the latest rest bias
  CalData c;
  c.setDefaults();
  float b[3];
  TEST_ASSERT_FALSE(c.gyroBias(25, b));
  c.table = t;
  c.has_rest_bias = 1;
  c.rest_temp_c = 31.0f;
  c.rest_bias[0] = 2.5f;  // table says 2.0 at 31 C -> offset +0.5
  c.rest_bias[1] = 4.0f;
  c.rest_bias[2] = 6.0f;
  TEST_ASSERT_TRUE(c.gyroBias(26.0f, b));
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 2.0f + 0.5f, b[0]);  // table(26)=2.0 (after EWMA 21C->2.0) +0.5
  c.seal();
  TEST_ASSERT_TRUE(c.valid());
  c.acc_scale[0] = 3.0f;
  c.seal();
  TEST_ASSERT_FALSE(c.valid());
}

static void test_sample_ring_redundancy() {
  SampleRing r;
  r.clear();
  mocap::SampleRecord out[4];
  uint16_t seq = 0;
  TEST_ASSERT_EQUAL(0, r.collect(out, 4, &seq));
  mocap::SampleRecord s = {};
  for (uint16_t k = 65533; k != 3; ++k) {  // crosses the u16 wrap
    s.t_us = k;
    r.push(k, s);
  }
  TEST_ASSERT_EQUAL(4, r.collect(out, 4, &seq));
  TEST_ASSERT_EQUAL_UINT16(2, seq);
  TEST_ASSERT_EQUAL_UINT32(65535, out[0].t_us);  // oldest first: 65535, 0, 1, 2
  TEST_ASSERT_EQUAL_UINT32(2, out[3].t_us);
  // a gap limits the run
  s.t_us = 5;
  r.push(5, s);
  TEST_ASSERT_EQUAL(1, r.collect(out, 4, &seq));
  s.t_us = 6;
  r.push(6, s);
  TEST_ASSERT_EQUAL(2, r.collect(out, 4, &seq));

  // Two consecutive TDMA frames (2 new samples per 20 ms) overlap by 2 samples.
  SampleRing q;
  q.clear();
  uint8_t f1[mocap::NODE_FRAME_MAX], f2[mocap::NODE_FRAME_MAX];
  for (uint16_t k = 100; k < 104; ++k) q.push(k, s);
  uint8_t n = q.collect(out, 4, &seq);
  size_t l1 = mocap::build_node_frame(f1, sizeof f1, 3, seq, 0, 0, 0, out, n);
  q.push(104, s);
  q.push(105, s);
  n = q.collect(out, 4, &seq);
  size_t l2 = mocap::build_node_frame(f2, sizeof f2, 3, seq, 0, 0, 0, out, n);
  mocap::NodeFrameHeader h1, h2;
  TEST_ASSERT_NOT_NULL(mocap::parse_node_frame(f1, l1, &h1));
  TEST_ASSERT_NOT_NULL(mocap::parse_node_frame(f2, l2, &h2));
  TEST_ASSERT_EQUAL_UINT16(103, h1.seq);
  TEST_ASSERT_EQUAL_UINT16(105, h2.seq);
  TEST_ASSERT_EQUAL(4, h2.n);  // 102..105: 2 previous + 2 new
}

static void test_led_patterns() {
  TEST_ASSERT_TRUE(led_select(true, true, false, true, false, true) == LedState::Booting);
  TEST_ASSERT_TRUE(led_select(false, false, false, true, false, true) == LedState::ImuError);
  TEST_ASSERT_TRUE(led_select(false, true, false, false, false, true) == LedState::NoId);
  TEST_ASSERT_TRUE(led_select(false, true, false, true, true, true) == LedState::LowBattery);
  TEST_ASSERT_TRUE(led_select(false, true, false, true, false, false) == LedState::Unsynced);
  TEST_ASSERT_TRUE(led_select(false, true, false, true, false, true) == LedState::Streaming);
  int on = 0;
  for (uint32_t t = 0; t < 1000; ++t) on += led_on(LedState::Streaming, t);
  TEST_ASSERT_EQUAL(50, on);
  on = 0;
  for (uint32_t t = 0; t < 1000; ++t) on += led_on(LedState::Unsynced, t);
  TEST_ASSERT_EQUAL(500, on);
}

static void test_cal_save_retries_after_failure() {
  CalSaveGate g;
  g.saved_crc = 7;
  TEST_ASSERT_FALSE(g.due(false, 8, 1000));
  TEST_ASSERT_TRUE(g.due(true, 8, 1000));  // explicit change: at once
  g.onQueued(8, 1000);
  TEST_ASSERT_FALSE(g.due(true, 8, 1000 + 5000));  // same important data, minimum interval not elapsed
  g.onFailed(1100);  // NVS write failed: stay due, but with backoff (no busy loop)
  TEST_ASSERT_FALSE(g.due(true, 8, 1100 + CAL_SAVE_RETRY_MS - 1));
  TEST_ASSERT_TRUE(g.due(true, 8, 1100 + CAL_SAVE_RETRY_MS));
  g.onQueued(8, 7000);
  TEST_ASSERT_FALSE(g.due(true, 8, 8000));
  TEST_ASSERT_TRUE(g.due(true, 8, 7000 + CAL_SAVE_MIN_INTERVAL_MS + 1));
}

static void test_i2c_health_loss_and_rate_limited_recovery() {
  I2cHealth h;
  for (int i = 0; i < I2C_FAIL_LIMIT - 1; ++i) h.onResult(false);
  TEST_ASSERT_FALSE(h.lost());
  h.onResult(true);  // a success resets the streak
  for (int i = 0; i < I2C_FAIL_LIMIT; ++i) h.onResult(false);
  TEST_ASSERT_TRUE(h.lost());
  TEST_ASSERT_TRUE(h.recoverDue(10));
  h.onRecoverAttempt(10);
  TEST_ASSERT_FALSE(h.recoverDue(10 + I2C_RECOVER_INTERVAL_MS - 1));
  TEST_ASSERT_TRUE(h.recoverDue(10 + I2C_RECOVER_INTERVAL_MS));
  h.streak = 0;  // re-init succeeded
  TEST_ASSERT_FALSE(h.recoverDue(100000));
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_q14_and_helpers);
  RUN_TEST(test_static_bias_learning_and_grid);
  RUN_TEST(test_rotation_90deg_and_saturation);
  RUN_TEST(test_unsynced_produces_nothing);
  RUN_TEST(test_accel_six_position_procedure);
  RUN_TEST(test_gyro_scale_procedure);
  RUN_TEST(test_gyro_scale_stale_still_time_after_sudden_start);
  RUN_TEST(test_temp_table);
  RUN_TEST(test_sample_ring_redundancy);
  RUN_TEST(test_led_patterns);
  RUN_TEST(test_cal_save_retries_after_failure);
  RUN_TEST(test_i2c_health_loss_and_rate_limited_recovery);
  return UNITY_END();
}

// Time-sync filter with simulated jittery beacons (SPEC 5.2), ImuClock PLL, TDMA slot math.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unity.h>

#include "imu_clock.h"
#include "sample_ring.h"
#include "time_sync.h"

using node::TimeSync;

void setUp() {}
void tearDown() {}

// Deterministic PRNG (xorshift) so the test is reproducible.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  double expo(double mean) { return -mean * log(1.0 - uni()); }
};

// A simulated node clock: local(t) = off + t * (1 + ppm 1e-6)   (t = true time = receiver time, us)
struct SimNode {
  double off;
  double ppm;
  TimeSync ts;
  int64_t local(double t) const { return static_cast<int64_t>(llround(off + t * (1.0 + ppm * 1e-6))); }
};

static constexpr double LAT_FIXED = 250.0;  // common TX->callback latency (us)

// Beacon RX latency: fixed + exponential jitter (mean 25 us) + 5 % late outliers of 1..6 ms.
static double latency(Rng& r) {
  double l = LAT_FIXED + r.expo(25.0);
  if (r.uni() < 0.05) l += 1000.0 + 5000.0 * r.uni();
  return l;
}

static void run_beacons(SimNode* nodes, int nn, Rng& r, double t0, double t1, double drop_prob = 0.02) {
  for (double tb = t0; tb < t1; tb += 100000.0) {
    for (int i = 0; i < nn; ++i) {
      if (r.uni() < drop_prob) continue;  // lost beacon
      const double trx = tb + latency(r);
      nodes[i].ts.onBeacon(nodes[i].local(trx), static_cast<int64_t>(tb));
      nodes[i].ts.poll(nodes[i].local(trx));
    }
  }
}

static void sync_converges(uint64_t seed) {
  Rng r(seed);
  SimNode n[3] = {{5.0e9, +35.0, {}}, {123.0, -42.0, {}}, {7.77e11, +3.0, {}}};
  const double start = 4.0e12;  // receiver running for ~46 days... 40-bit time well beyond 2^32
  run_beacons(n, 3, r, start, start + 2.0e6);
  for (auto& x : n) TEST_ASSERT_TRUE_MESSAGE(x.ts.synced(), "not synced after 2 s");
  run_beacons(n, 3, r, start + 2.0e6, start + 60.0e6);

  // Evaluate at random instants within the next beacon interval (coasting on the model).
  double worst_inter = 0, worst_abs = 0;
  for (int k = 0; k < 200; ++k) {
    const double t = start + 60.0e6 + r.uni() * 100000.0;
    int64_t est[3];
    for (int i = 0; i < 3; ++i) {
      est[i] = n[i].ts.model().toRemote(n[i].local(t));
      // the filter estimates remote time minus the (common) RX latency
      const double e = fabs(static_cast<double>(est[i]) - (t - LAT_FIXED));
      worst_abs = e > worst_abs ? e : worst_abs;
    }
    for (int i = 1; i < 3; ++i) {
      const double e = fabs(static_cast<double>(est[i] - est[0]));
      worst_inter = e > worst_inter ? e : worst_inter;
    }
  }
  printf("worst inter-node %.1f us, worst abs (vs t - common latency) %.1f us\n", worst_inter, worst_abs);
  TEST_ASSERT_TRUE_MESSAGE(worst_inter < 100.0, "inter-node skew >= 100 us");
  TEST_ASSERT_TRUE(worst_abs < 120.0);
  // skew: remote-local offset changes by -ppm
  TEST_ASSERT_FLOAT_WITHIN(4e-6f, -35e-6f, n[0].ts.model().skew);
  TEST_ASSERT_FLOAT_WITHIN(4e-6f, +42e-6f, n[1].ts.model().skew);
  TEST_ASSERT_TRUE(n[0].ts.stats().rejected > 0);  // outliers were rejected
}

static void test_sync_converges_and_tracks_skew() {
  const uint64_t seeds[] = {12345, 1, 2024, 987654321, 55};
  for (uint64_t s : seeds) sync_converges(s);
}

static void test_toLocal_inverts_toRemote() {
  node::TimeSyncModel m;
  m.valid = m.synced = true;
  m.t_ref = 1000000;
  m.off_ref = 987654321;
  m.off_frac = 0.3f;
  m.skew = 25e-6f;
  for (int64_t l = 900000; l < 1300000; l += 7919) {
    const int64_t rr = m.toRemote(l);
    const int64_t back = m.toLocal(rr);
    TEST_ASSERT_TRUE(llabs(back - l) <= 1);
  }
}

static void test_sync_loss_and_reacquire() {
  Rng r(777);
  SimNode n[1] = {{1.0e6, 10.0, {}}};
  run_beacons(n, 1, r, 1.0e9, 1.0e9 + 3.0e6, 0.0);
  TEST_ASSERT_TRUE(n[0].ts.synced());
  // receiver silent for 1.5 s
  n[0].ts.poll(n[0].local(1.0e9 + 3.0e6 + 1.5e6));
  TEST_ASSERT_FALSE(n[0].ts.synced());
  TEST_ASSERT_EQUAL(1, n[0].ts.stats().timeouts);
  run_beacons(n, 1, r, 1.0e9 + 4.5e6, 1.0e9 + 6.0e6, 0.0);
  TEST_ASSERT_TRUE(n[0].ts.synced());
}

static void test_receiver_restart_resets() {
  Rng r(99);
  SimNode n[1] = {{3.0e8, -20.0, {}}};
  run_beacons(n, 1, r, 5.0e9, 5.0e9 + 3.0e6, 0.0);
  TEST_ASSERT_TRUE(n[0].ts.synced());
  // Receiver reboots: its time restarts near 0 while the node clock continues.
  // Express as true time continuing, remote time jumping back by 5e9.
  const uint32_t resets_before = n[0].ts.stats().resets;
  for (int k = 0; k < 40; ++k) {
    const double t = 5.0e9 + 3.0e6 + k * 100000.0;
    const double trx = t + latency(r);
    n[0].ts.onBeacon(n[0].local(trx), static_cast<int64_t>(t - 5.0e9 + 1.0e6));
  }
  TEST_ASSERT_TRUE(n[0].ts.stats().resets > resets_before);
  TEST_ASSERT_TRUE(n[0].ts.synced());
  const double t = 5.0e9 + 3.0e6 + 40 * 100000.0;
  const double est = static_cast<double>(n[0].ts.model().toRemote(n[0].local(t)));
  TEST_ASSERT_TRUE(fabs(est - (t - 5.0e9 + 1.0e6 - LAT_FIXED)) < 150.0);
}

static void test_imu_clock_pll() {
  // IMU runs 0.8 % slow relative to nominal; INT timestamps carry +-15 us ISR jitter; batches of 1..3.
  Rng r(4242);
  const double ts_true = 2016.0;
  node::ImuClock c(2000.0f);
  c.setPeriod(2000.0f);
  double t = 1.0e6;
  int64_t out[8];
  double worst = 0;
  for (int it = 0; it < 6000; ++it) {
    const int n = 1 + static_cast<int>(r.uni() * 3);
    t += n * ts_true;
    const int64_t meas = static_cast<int64_t>(t + (r.uni() - 0.5) * 30.0);
    c.assign(n, meas, out);
    if (it > 3000) {
      for (int i = 0; i < n; ++i) {
        const double truth = t - (n - 1 - i) * ts_true;
        const double e = fabs(out[i] - truth);
        worst = e > worst ? e : worst;
      }
    }
  }
  printf("imu clock: period %.3f us (true %.3f), worst sample time error %.1f us\n", c.period(), ts_true, worst);
  TEST_ASSERT_FLOAT_WITHIN(1.0f, static_cast<float>(ts_true), c.period());
  TEST_ASSERT_TRUE(worst < 20.0);
  // A wrong INT association (2 ms off) is treated as an anomaly, not followed.
  t += ts_true;
  TEST_ASSERT_FALSE(c.assign(1, static_cast<int64_t>(t + 2016.0), out));
  TEST_ASSERT_TRUE(fabs(out[0] - t) < 20.0);
}

static void test_tdma_slots() {
  // node i transmits when t mod 20000 == i*1250 + 100
  for (uint8_t id = 0; id < 15; ++id) {
    const int64_t now = 1234567890123LL;
    const int64_t tx = node::tdma_next_tx(now, id);
    TEST_ASSERT_TRUE(tx > now);
    TEST_ASSERT_TRUE(tx - now <= 20000);
    TEST_ASSERT_EQUAL_INT64(id * 1250 + 100, tx % 20000);
  }
  // exactly at the slot instant -> next frame
  TEST_ASSERT_EQUAL_INT64(40100, node::tdma_next_tx(20100, 0));
  TEST_ASSERT_EQUAL_INT64(20100, node::tdma_next_tx(20099, 0));
}

static void test_grid_seq_shared_across_wrap() {
  // seq = grid index low 16 bits: identical for all nodes at the same instant, +1 per 10 ms,
  // continuous across the 2^32 us wrap of the u32 t_us field (thanks to the 40-bit beacon time).
  const int64_t t_before = (int64_t(1) << 32) - 7296 - 10000;  // multiple of 10000 just below 2^32
  TEST_ASSERT_EQUAL_INT64(0, t_before % 10000);
  const uint16_t s0 = node::grid_seq(t_before);
  const uint16_t s1 = node::grid_seq(t_before + 10000);
  const uint16_t s2 = node::grid_seq(t_before + 20000);
  TEST_ASSERT_EQUAL_UINT16(static_cast<uint16_t>(s0 + 1), s1);
  TEST_ASSERT_EQUAL_UINT16(static_cast<uint16_t>(s0 + 2), s2);
  TEST_ASSERT_TRUE(static_cast<uint32_t>(t_before + 20000) < static_cast<uint32_t>(t_before));  // u32 wrapped
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_sync_converges_and_tracks_skew);
  RUN_TEST(test_toLocal_inverts_toRemote);
  RUN_TEST(test_sync_loss_and_reacquire);
  RUN_TEST(test_receiver_restart_resets);
  RUN_TEST(test_imu_clock_pll);
  RUN_TEST(test_tdma_slots);
  RUN_TEST(test_grid_seq_shared_across_wrap);
  return UNITY_END();
}

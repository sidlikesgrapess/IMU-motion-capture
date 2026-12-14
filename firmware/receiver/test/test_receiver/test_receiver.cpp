// Receiver logic: de-dup with redundancy, loss/dup statistics, CRC rejection, seq wrap, re-base,
// STATUS snapshot, SPSC ring, host stream framing (SPEC 5.3, 7).
#include <string.h>
#include <unity.h>

#include <thread>

#include "cobs.h"
#include "crc16.h"
#include "mocap_frames.h"
#include "rx_dedup.h"
#include "spsc_ring.h"

using namespace mocap;

void setUp() {}
void tearDown() {}

struct Fwd {
  uint16_t seq[1000];
  uint8_t node[1000];
  int n = 0;
  static void fn(void* ctx, const NodeFrameHeader& h, uint16_t seq, const SampleRecord& s, int8_t) {
    Fwd* f = static_cast<Fwd*>(ctx);
    TEST_ASSERT_EQUAL_UINT32(seq, s.t_us / 10000 % 65536);  // record matches its seq
    f->seq[f->n] = seq;
    f->node[f->n] = h.node_id;
    f->n++;
  }
};

// Builds the frame a node sends when its newest sample is `newest` (4 samples: newest-3..newest).
static size_t frame(uint8_t* buf, uint8_t node, uint16_t newest, uint8_t n = 4) {
  SampleRecord s[4];
  memset(s, 0, sizeof s);
  for (uint8_t i = 0; i < n; ++i) {
    const uint16_t q = static_cast<uint16_t>(newest - (n - 1 - i));
    s[i].t_us = static_cast<uint32_t>(q) * 10000u;
  }
  return build_node_frame(buf, NODE_FRAME_MAX, node, newest, 200, 30, ST_TIME_SYNCED, s, n);
}

static void test_redundancy_forwards_each_sample_once() {
  rx::Dedup d;
  d.reset();
  Fwd f;
  uint8_t b[NODE_FRAME_MAX];
  int64_t t = 1000000;
  // frames every 20 ms, 2 new samples each, newest seq 3,5,7,...
  for (uint16_t s = 3; s < 203; s += 2, t += 20000) {
    const size_t len = frame(b, 4, s);
    d.onFrame(b, static_cast<int>(len), -55, t, Fwd::fn, &f);
  }
  TEST_ASSERT_EQUAL(202, f.n);  // newest 3..201 -> seq 0..201 exactly once
  for (int i = 0; i < f.n; ++i) TEST_ASSERT_EQUAL_UINT16(i, f.seq[i]);
  const rx::NodeStats& ns = d.node(4);
  TEST_ASSERT_EQUAL(0, ns.lost_total);
  TEST_ASSERT_EQUAL(0, ns.dup_total);
}

static void test_single_frame_loss_is_recovered_double_is_counted() {
  rx::Dedup d;
  d.reset();
  Fwd f;
  uint8_t b[NODE_FRAME_MAX];
  int64_t t = 0;
  auto send = [&](uint16_t s) {
    const size_t len = frame(b, 1, s);
    d.onFrame(b, static_cast<int>(len), -60, t += 20000, Fwd::fn, &f);
  };
  send(11);  // 8..11
  // frame with newest 13 lost -> 15 carries 12..15: nothing lost
  send(15);
  TEST_ASSERT_EQUAL(0, d.node(1).lost_total);
  TEST_ASSERT_EQUAL(8, f.n);
  // two consecutive frames lost (17, 19) -> 21 carries 18..21: 16, 17 lost
  send(21);
  TEST_ASSERT_EQUAL(2, d.node(1).lost_total);
  TEST_ASSERT_EQUAL(12, f.n);
  // duplicate frame
  send(21);
  TEST_ASSERT_EQUAL(1, d.node(1).dup_total);
  TEST_ASSERT_EQUAL(12, f.n);
  // older frame arriving late: no new samples -> dup
  send(19);
  TEST_ASSERT_EQUAL(2, d.node(1).dup_total);

  HostStatusEntry e[16];
  const uint8_t n = d.snapshot(t, e, 16);
  TEST_ASSERT_EQUAL(1, n);
  TEST_ASSERT_EQUAL(1, e[0].node_id);
  TEST_ASSERT_EQUAL(12, e[0].rx);
  TEST_ASSERT_EQUAL(2, e[0].lost);
  TEST_ASSERT_EQUAL(2, e[0].dup);
  TEST_ASSERT_EQUAL(-60, e[0].rssi);
  // window counters reset
  TEST_ASSERT_EQUAL(1, d.snapshot(t, e, 16));
  TEST_ASSERT_EQUAL(0, e[0].rx);
  // node silent > 5 s disappears from STATUS
  TEST_ASSERT_EQUAL(0, d.snapshot(t + 6000000, e, 16));
}

static void test_seq_wrap() {
  rx::Dedup d;
  d.reset();
  Fwd f;
  uint8_t b[NODE_FRAME_MAX];
  int64_t t = 0;
  for (uint32_t s = 65531; s < 65531 + 12; s += 2) {
    const size_t len = frame(b, 2, static_cast<uint16_t>(s));
    d.onFrame(b, static_cast<int>(len), -50, t += 20000, Fwd::fn, &f);
  }
  TEST_ASSERT_EQUAL(4 + 10, f.n);
  for (int i = 1; i < f.n; ++i) TEST_ASSERT_EQUAL_UINT16(static_cast<uint16_t>(f.seq[i - 1] + 1), f.seq[i]);
  TEST_ASSERT_EQUAL(0, d.node(2).lost_total);
}

static void test_bad_frames_rejected() {
  rx::Dedup d;
  d.reset();
  Fwd f;
  uint8_t b[NODE_FRAME_MAX];
  size_t len = frame(b, 5, 100);
  b[20] ^= 0x10;
  TEST_ASSERT_EQUAL(-1, d.onFrame(b, static_cast<int>(len), -50, 0, Fwd::fn, &f));
  TEST_ASSERT_EQUAL(1, d.node(5).crc_err_total);
  len = frame(b, 5, 100);
  TEST_ASSERT_EQUAL(-1, d.onFrame(b, static_cast<int>(len - 1), -50, 0, Fwd::fn, &f));  // truncated
  b[4] = 3;  // n field inconsistent with length
  TEST_ASSERT_EQUAL(-1, d.onFrame(b, static_cast<int>(len), -50, 0, Fwd::fn, &f));
  TEST_ASSERT_EQUAL(0, f.n);
  TEST_ASSERT_EQUAL(3, d.invalidFrames());
  // SPEC 5.1: node_id is 0..14 (slot 15 is the receiver's BEACON slot): never forwarded to the host
  len = frame(b, N_SEG, 100);
  TEST_ASSERT_EQUAL(-1, d.onFrame(b, static_cast<int>(len), -50, 0, Fwd::fn, &f));
  TEST_ASSERT_EQUAL(0, f.n);
  // a corrupt frame claiming the spare slot is not attributed to any node
  b[20] ^= 0x10;
  TEST_ASSERT_EQUAL(-1, d.onFrame(b, static_cast<int>(len), -50, 0, Fwd::fn, &f));
  TEST_ASSERT_EQUAL(0, d.node(N_SEG).crc_err_total);
}

static void test_rebase_after_restart_and_stale() {
  rx::Dedup d;
  d.reset();
  Fwd f;
  uint8_t b[NODE_FRAME_MAX];
  int64_t t = 0;
  size_t len = frame(b, 0, 5000);
  d.onFrame(b, static_cast<int>(len), -50, t += 20000, Fwd::fn, &f);
  TEST_ASSERT_EQUAL(4, f.n);
  // receiver time base restarted: seqs jump back far -> accepted, no loss
  len = frame(b, 0, 10);
  TEST_ASSERT_EQUAL(4, d.onFrame(b, static_cast<int>(len), -50, t += 20000, Fwd::fn, &f));
  TEST_ASSERT_EQUAL(0, d.node(0).lost_total);
  // node silent for 3 s, comes back further on: re-based, no loss counted, all 4 forwarded
  len = frame(b, 0, 400);
  TEST_ASSERT_EQUAL(4, d.onFrame(b, static_cast<int>(len), -50, t += 3000000, Fwd::fn, &f));
  TEST_ASSERT_EQUAL(0, d.node(0).lost_total);
  // nodes are independent
  len = frame(b, 14, 400);
  TEST_ASSERT_EQUAL(4, d.onFrame(b, static_cast<int>(len), -50, t, Fwd::fn, &f));
}

static void test_spsc_ring_threads() {
  static SpscRing<uint32_t, 64> r;
  constexpr uint32_t N = 200000;
  std::thread prod([&] {
    for (uint32_t i = 0; i < N;) {
      if (r.push(i)) ++i;
    }
  });
  uint32_t expect = 0;
  while (expect < N) {
    uint32_t v;
    if (r.pop(&v)) {
      TEST_ASSERT_EQUAL_UINT32(expect, v);
      ++expect;
    }
  }
  prod.join();
  TEST_ASSERT_EQUAL(0, r.size());
  // full ring refuses
  for (uint32_t i = 0; i < 64; ++i) TEST_ASSERT_TRUE(r.push(i));
  TEST_ASSERT_FALSE(r.push(99));
  TEST_ASSERT_NULL(r.reserve());
}

static void test_host_stream_decodes() {
  // SAMPLE + TIME + STATUS COBS-framed back-to-back, then split on 0x00 and decoded.
  uint8_t stream[512];
  size_t pos = 0;
  uint8_t dec[64];
  NodeFrameHeader h = {TYPE_NODE_FRAME, 3, 0, 1, 190, 28, 0};
  SampleRecord s = {};
  s.t_us = 0;  // zeros inside the payload exercise COBS
  s.q[0] = 16384;
  size_t n = build_host_sample(dec, sizeof dec, h, 0, s, -40);
  pos += cobs_encode_frame(dec, n, stream + pos, sizeof stream - pos);
  n = build_host_time(dec, sizeof dec, 1, 123456);
  pos += cobs_encode_frame(dec, n, stream + pos, sizeof stream - pos);
  HostStatusEntry e = {3, -40, 100, 0, 0};
  n = build_host_status(dec, sizeof dec, 999, &e, 1);
  pos += cobs_encode_frame(dec, n, stream + pos, sizeof stream - pos);

  const uint8_t types[3] = {TYPE_SAMPLE, TYPE_TIME, TYPE_STATUS};
  const size_t lens[3] = {34, 10, 18};
  size_t start = 0;
  int k = 0;
  for (size_t i = 0; i < pos; ++i) {
    if (stream[i] != 0) continue;
    uint8_t out[64];
    const size_t m = cobs_decode(stream + start, i - start, out, sizeof out);
    TEST_ASSERT_EQUAL(lens[k], m);
    TEST_ASSERT_EQUAL_HEX8(types[k], out[0]);
    TEST_ASSERT_TRUE(crc16_check(out, m));
    start = i + 1;
    k++;
  }
  TEST_ASSERT_EQUAL(3, k);
}

static void test_uart_budget() {
  // 15 nodes x 100 samples/s x (34 B + COBS overhead 1 + delimiter 1) + TIME + STATUS fits 921600 8N1.
  const double bytes_per_s = 15 * 100 * (34 + 2) + 20 * (10 + 2) + 1 * (8 + 15 * 8 + 2 + 2);
  const double capacity = 921600.0 / 10.0;
  TEST_ASSERT_TRUE(bytes_per_s < 0.65 * capacity);
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_redundancy_forwards_each_sample_once);
  RUN_TEST(test_single_frame_loss_is_recovered_double_is_counted);
  RUN_TEST(test_seq_wrap);
  RUN_TEST(test_bad_frames_rejected);
  RUN_TEST(test_rebase_after_restart_and_stale);
  RUN_TEST(test_spsc_ring_threads);
  RUN_TEST(test_host_stream_decodes);
  RUN_TEST(test_uart_budget);
  return UNITY_END();
}

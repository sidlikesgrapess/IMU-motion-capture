// Protocol, CRC, COBS, struct packing and frame building (SPEC 3, 5.1-5.3).
#include <stddef.h>
#include <string.h>
#include <unity.h>

#include "cobs.h"
#include "crc16.h"
#include "mocap_frames.h"
#include "mocap_proto.h"

using namespace mocap;

void setUp() {}
void tearDown() {}

static void test_crc_check_value() {
  const char* s = "123456789";
  TEST_ASSERT_EQUAL_HEX16(0x29B1, crc16(s, 9));
  // incremental == one-shot
  uint16_t c = crc16_update(CRC16_INIT, s, 4);
  c = crc16_update(c, s + 4, 5);
  TEST_ASSERT_EQUAL_HEX16(0x29B1, c);
  TEST_ASSERT_EQUAL_HEX16(0xFFFF, crc16("", 0));
}

static void test_crc_append_le() {
  uint8_t b[11];
  memcpy(b, "123456789", 9);
  TEST_ASSERT_EQUAL(11, crc16_append(b, 9));
  TEST_ASSERT_EQUAL_HEX8(0xB1, b[9]);  // little-endian
  TEST_ASSERT_EQUAL_HEX8(0x29, b[10]);
  TEST_ASSERT_TRUE(crc16_check(b, 11));
  b[3] ^= 0x01;
  TEST_ASSERT_FALSE(crc16_check(b, 11));
}

static void cobs_roundtrip(const uint8_t* in, size_t len) {
  uint8_t enc[600], dec[600];
  const size_t n = cobs_encode_frame(in, len, enc, sizeof enc);
  TEST_ASSERT_TRUE(n > 0);
  TEST_ASSERT_TRUE(n <= cobs_max_encoded(len) + 1);
  TEST_ASSERT_EQUAL_HEX8(0x00, enc[n - 1]);
  for (size_t i = 0; i + 1 < n; ++i) TEST_ASSERT_NOT_EQUAL(0, enc[i]);
  const size_t m = cobs_decode(enc, n - 1, dec, sizeof dec);
  TEST_ASSERT_EQUAL(len, m);
  TEST_ASSERT_EQUAL_MEMORY(in, dec, len);
}

static void test_cobs_vectors() {
  // Wikipedia / Cheshire-Baker examples
  const uint8_t a[] = {0x00};
  const uint8_t a_enc[] = {0x01, 0x01};
  const uint8_t b[] = {0x00, 0x00};
  const uint8_t b_enc[] = {0x01, 0x01, 0x01};
  const uint8_t c[] = {0x11, 0x22, 0x00, 0x33};
  const uint8_t c_enc[] = {0x03, 0x11, 0x22, 0x02, 0x33};
  const uint8_t d[] = {0x11, 0x00, 0x00, 0x00};
  const uint8_t d_enc[] = {0x02, 0x11, 0x01, 0x01, 0x01};
  uint8_t out[16];
  TEST_ASSERT_EQUAL(sizeof a_enc, cobs_encode(a, sizeof a, out, sizeof out));
  TEST_ASSERT_EQUAL_MEMORY(a_enc, out, sizeof a_enc);
  TEST_ASSERT_EQUAL(sizeof b_enc, cobs_encode(b, sizeof b, out, sizeof out));
  TEST_ASSERT_EQUAL_MEMORY(b_enc, out, sizeof b_enc);
  TEST_ASSERT_EQUAL(sizeof c_enc, cobs_encode(c, sizeof c, out, sizeof out));
  TEST_ASSERT_EQUAL_MEMORY(c_enc, out, sizeof c_enc);
  TEST_ASSERT_EQUAL(sizeof d_enc, cobs_encode(d, sizeof d, out, sizeof out));
  TEST_ASSERT_EQUAL_MEMORY(d_enc, out, sizeof d_enc);
}

static void test_cobs_long_runs() {
  uint8_t in[600];
  for (size_t i = 0; i < sizeof in; ++i) in[i] = static_cast<uint8_t>(i % 255 + 1);  // no zeros
  // 254 non-zero bytes: canonical encoding is FF + 254 bytes (no trailing empty block)
  uint8_t enc[600];
  const size_t n = cobs_encode(in, 254, enc, sizeof enc);
  TEST_ASSERT_EQUAL(255, n);
  TEST_ASSERT_EQUAL_HEX8(0xFF, enc[0]);
  cobs_roundtrip(in, 254);
  cobs_roundtrip(in, 255);
  cobs_roundtrip(in, 508);
  in[100] = 0;
  in[253] = 0;
  in[254] = 0;
  cobs_roundtrip(in, 520);
  for (size_t len = 1; len < 40; ++len) {
    uint8_t x[40];
    for (size_t i = 0; i < len; ++i) x[i] = static_cast<uint8_t>((i * 7) % 3 == 0 ? 0 : i);
    cobs_roundtrip(x, len);
  }
}

static void test_cobs_rejects_malformed() {
  uint8_t out[16];
  const uint8_t bad1[] = {0x05, 0x11, 0x22};  // block runs past the end
  TEST_ASSERT_EQUAL(0, cobs_decode(bad1, sizeof bad1, out, sizeof out));
  const uint8_t bad2[] = {0x03, 0x11, 0x00, 0x22};  // zero inside block
  TEST_ASSERT_EQUAL(0, cobs_decode(bad2, sizeof bad2, out, sizeof out));
  uint8_t tiny[2];
  const uint8_t ok[] = {0x04, 1, 2, 3};
  TEST_ASSERT_EQUAL(0, cobs_decode(ok, sizeof ok, tiny, sizeof tiny));  // overflow
}

static void test_struct_sizes_and_offsets() {
  TEST_ASSERT_EQUAL(26, sizeof(SampleRecord));
  TEST_ASSERT_EQUAL(0, offsetof(SampleRecord, t_us));
  TEST_ASSERT_EQUAL(4, offsetof(SampleRecord, q));
  TEST_ASSERT_EQUAL(12, offsetof(SampleRecord, acc));
  TEST_ASSERT_EQUAL(18, offsetof(SampleRecord, gyr));
  TEST_ASSERT_EQUAL(24, offsetof(SampleRecord, flags));
  TEST_ASSERT_EQUAL(25, offsetof(SampleRecord, rsv));

  TEST_ASSERT_EQUAL(8, sizeof(NodeFrameHeader));
  TEST_ASSERT_EQUAL(2, offsetof(NodeFrameHeader, seq));
  TEST_ASSERT_EQUAL(4, offsetof(NodeFrameHeader, n));
  TEST_ASSERT_EQUAL(5, offsetof(NodeFrameHeader, batt));
  TEST_ASSERT_EQUAL(6, offsetof(NodeFrameHeader, temp_c));
  TEST_ASSERT_EQUAL(7, offsetof(NodeFrameHeader, status));
  TEST_ASSERT_EQUAL(114, NODE_FRAME_MAX);

  TEST_ASSERT_EQUAL(14, sizeof(Beacon));
  TEST_ASSERT_EQUAL(2, offsetof(Beacon, beacon_seq));
  TEST_ASSERT_EQUAL(4, offsetof(Beacon, t_us));
  TEST_ASSERT_EQUAL(8, offsetof(Beacon, frame_us));
  TEST_ASSERT_EQUAL(10, offsetof(Beacon, slot_us));
  TEST_ASSERT_EQUAL(12, offsetof(Beacon, crc16));

  TEST_ASSERT_EQUAL(34, sizeof(HostSample));
  TEST_ASSERT_EQUAL(2, offsetof(HostSample, seq));
  TEST_ASSERT_EQUAL(4, offsetof(HostSample, t_us));
  TEST_ASSERT_EQUAL(8, offsetof(HostSample, q));
  TEST_ASSERT_EQUAL(16, offsetof(HostSample, acc));
  TEST_ASSERT_EQUAL(22, offsetof(HostSample, gyr));
  TEST_ASSERT_EQUAL(28, offsetof(HostSample, flags));
  TEST_ASSERT_EQUAL(29, offsetof(HostSample, batt));
  TEST_ASSERT_EQUAL(30, offsetof(HostSample, temp_c));
  TEST_ASSERT_EQUAL(31, offsetof(HostSample, rssi));
  TEST_ASSERT_EQUAL(32, offsetof(HostSample, crc16));

  TEST_ASSERT_EQUAL(8, sizeof(HostStatusHeader));
  TEST_ASSERT_EQUAL(8, sizeof(HostStatusEntry));
  TEST_ASSERT_EQUAL(10, sizeof(HostTime));
}

static SampleRecord mk(uint32_t t, int16_t base) {
  SampleRecord r;
  r.t_us = t;
  for (int k = 0; k < 4; ++k) r.q[k] = static_cast<int16_t>(base + k);
  for (int k = 0; k < 3; ++k) {
    r.acc[k] = static_cast<int16_t>(-base - k);
    r.gyr[k] = static_cast<int16_t>(base * 2 + k);
  }
  r.flags = FL_AT_REST;
  r.rsv = 0;
  return r;
}

static void test_node_frame_build_parse() {
  SampleRecord s[4] = {mk(10000, 1), mk(20000, 2), mk(30000, 3), mk(40000, 4)};
  for (uint8_t n = 1; n <= 4; ++n) {
    uint8_t buf[NODE_FRAME_MAX];
    const size_t len = build_node_frame(buf, sizeof buf, 7, 1234, 200, -5, ST_TIME_SYNCED | ST_ACCEL_CAL, s, n);
    TEST_ASSERT_EQUAL(8 + 26 * n + 2, len);
    // wire image spot checks (little-endian)
    TEST_ASSERT_EQUAL_HEX8(0x01, buf[0]);
    TEST_ASSERT_EQUAL(7, buf[1]);
    TEST_ASSERT_EQUAL_HEX8(1234 & 0xFF, buf[2]);
    TEST_ASSERT_EQUAL_HEX8(1234 >> 8, buf[3]);
    TEST_ASSERT_EQUAL(n, buf[4]);
    TEST_ASSERT_EQUAL(200, buf[5]);
    TEST_ASSERT_EQUAL(static_cast<uint8_t>(-5), buf[6]);
    TEST_ASSERT_EQUAL_HEX8(0x10, buf[8]);  // t_us of first sample = 10000 = 0x2710
    TEST_ASSERT_EQUAL_HEX8(0x27, buf[9]);
    const uint16_t crc = crc16(buf, len - 2);
    TEST_ASSERT_EQUAL_HEX8(crc & 0xFF, buf[len - 2]);
    TEST_ASSERT_EQUAL_HEX8(crc >> 8, buf[len - 1]);

    NodeFrameHeader h;
    const uint8_t* recs = parse_node_frame(buf, len, &h);
    TEST_ASSERT_NOT_NULL(recs);
    TEST_ASSERT_EQUAL(n, h.n);
    TEST_ASSERT_EQUAL(1234, h.seq);
    TEST_ASSERT_EQUAL_MEMORY(s, recs, 26u * n);
    // corrupted / truncated frames are rejected
    TEST_ASSERT_NULL(parse_node_frame(buf, len - 1, &h));
    buf[10] ^= 0x40;
    TEST_ASSERT_NULL(parse_node_frame(buf, len, &h));
  }
  uint8_t buf[NODE_FRAME_MAX];
  TEST_ASSERT_EQUAL(0, build_node_frame(buf, sizeof buf, 0, 0, 0, 0, 0, s, 0));
  TEST_ASSERT_EQUAL(0, build_node_frame(buf, sizeof buf, 0, 0, 0, 0, 0, s, 5));
  TEST_ASSERT_EQUAL(0, build_node_frame(buf, 50, 0, 0, 0, 0, 0, s, 4));
}

static void test_beacon() {
  uint8_t buf[14];
  const uint64_t t = (static_cast<uint64_t>(3) << 32) | 0x89ABCDEFu;
  TEST_ASSERT_EQUAL(14, build_beacon(buf, sizeof buf, 0x0102, t));
  TEST_ASSERT_EQUAL_HEX8(0x02, buf[0]);
  TEST_ASSERT_EQUAL_HEX8(0x03, buf[1]);  // epoch in rsv
  TEST_ASSERT_EQUAL_HEX8(0x02, buf[2]);
  TEST_ASSERT_EQUAL_HEX8(0x01, buf[3]);
  TEST_ASSERT_EQUAL_HEX8(0xEF, buf[4]);
  TEST_ASSERT_EQUAL_HEX8(0x89, buf[7]);
  TEST_ASSERT_EQUAL_HEX8(20000 & 0xFF, buf[8]);
  TEST_ASSERT_EQUAL_HEX8(1250 & 0xFF, buf[10]);
  Beacon b;
  TEST_ASSERT_TRUE(parse_beacon(buf, 14, &b));
  TEST_ASSERT_EQUAL_UINT64(t, beacon_time64(b));
  TEST_ASSERT_EQUAL(20000, b.frame_us);
  TEST_ASSERT_EQUAL(1250, b.slot_us);
  buf[5] ^= 1;
  TEST_ASSERT_FALSE(parse_beacon(buf, 14, &b));
  TEST_ASSERT_FALSE(parse_beacon(buf, 13, &b));
}

static void test_host_frames() {
  NodeFrameHeader h = {TYPE_NODE_FRAME, 9, 0, 1, 210, 31, 0};
  const SampleRecord s = mk(123450000u, 100);
  uint8_t buf[64];
  TEST_ASSERT_EQUAL(34, build_host_sample(buf, sizeof buf, h, 0xBEEF, s, -60));
  TEST_ASSERT_EQUAL_HEX8(0x10, buf[0]);
  TEST_ASSERT_EQUAL(9, buf[1]);
  TEST_ASSERT_EQUAL_HEX8(0xEF, buf[2]);
  TEST_ASSERT_EQUAL_HEX8(0xBE, buf[3]);
  HostSample hs;
  memcpy(&hs, buf, sizeof hs);
  TEST_ASSERT_EQUAL_UINT32(123450000u, hs.t_us);
  TEST_ASSERT_EQUAL_INT16(100, hs.q[0]);
  TEST_ASSERT_EQUAL_INT16(-102, hs.acc[2]);
  TEST_ASSERT_EQUAL_INT16(202, hs.gyr[2]);
  TEST_ASSERT_EQUAL(FL_AT_REST, hs.flags);
  TEST_ASSERT_EQUAL(210, hs.batt);
  TEST_ASSERT_EQUAL(31, hs.temp_c);
  TEST_ASSERT_EQUAL(-60, hs.rssi);
  TEST_ASSERT_TRUE(crc16_check(buf, 34));

  TEST_ASSERT_EQUAL(10, build_host_time(buf, sizeof buf, 7, 0xDEADBEEF));
  TEST_ASSERT_EQUAL_HEX8(0x12, buf[0]);
  TEST_ASSERT_TRUE(crc16_check(buf, 10));

  HostStatusEntry e[2] = {{0, -50, 100, 1, 2}, {14, -70, 99, 0, 0}};
  TEST_ASSERT_EQUAL(8 + 16 + 2, build_host_status(buf, sizeof buf, 42, e, 2));
  TEST_ASSERT_EQUAL_HEX8(0x11, buf[0]);
  TEST_ASSERT_EQUAL(2, buf[1]);
  TEST_ASSERT_EQUAL(14, buf[16]);
  TEST_ASSERT_TRUE(crc16_check(buf, 26));
  TEST_ASSERT_EQUAL(10, build_host_status(buf, sizeof buf, 42, nullptr, 0));
}

static void test_seq_diff() {
  TEST_ASSERT_EQUAL(1, seq_diff(0, 65535));
  TEST_ASSERT_EQUAL(-1, seq_diff(65535, 0));
  TEST_ASSERT_EQUAL(100, seq_diff(50, 65486));
  TEST_ASSERT_EQUAL(0, seq_diff(7, 7));
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_crc_check_value);
  RUN_TEST(test_crc_append_le);
  RUN_TEST(test_cobs_vectors);
  RUN_TEST(test_cobs_long_runs);
  RUN_TEST(test_cobs_rejects_malformed);
  RUN_TEST(test_struct_sizes_and_offsets);
  RUN_TEST(test_node_frame_build_parse);
  RUN_TEST(test_beacon);
  RUN_TEST(test_host_frames);
  RUN_TEST(test_seq_diff);
  return UNITY_END();
}

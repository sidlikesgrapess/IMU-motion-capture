// gen_vectors.cpp -- host-compiled generator of wire-format test vectors (SPEC 5.1-5.3).
//
// Uses ONLY firmware/common (mocap_proto.h, crc16, cobs, mocap_frames) to build frames, then dumps
// the inputs plus the resulting bytes as JSON. host/tests/test_fw_vectors.py decodes the bytes with
// host/mocap/protocol.py and compares every field, proving firmware and host agree byte-for-byte.
//
// Build + run: see build.sh / build.ps1 in this directory. Output is deterministic.
//   usage: gen_vectors <out.json>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cobs.h"
#include "crc16.h"
#include "mocap_frames.h"
#include "mocap_proto.h"

using namespace mocap;

static int g_fail = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) {                                                        \
      fprintf(stderr, "SELF-CHECK FAILED line %d: %s\n", __LINE__, #c); \
      ++g_fail;                                                        \
    }                                                                  \
  } while (0)

// ---- deterministic PRNG (xorshift32) -----------------------------------------------------------
static uint32_t g_rng = 0x1234ABCDu;
static uint32_t rnd() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}
static int16_t rnd16() { return static_cast<int16_t>(rnd() >> 8); }

// ---- JSON helpers -------------------------------------------------------------------------------
static std::string hex(const uint8_t* p, size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s;
  s.reserve(n * 2);
  for (size_t i = 0; i < n; ++i) {
    s += d[p[i] >> 4];
    s += d[p[i] & 15];
  }
  return s;
}
static std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
#include <stdarg.h>
static std::string fmt(const char* f, ...) {
  char buf[8192];
  va_list ap;
  va_start(ap, f);
  const int n = vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  if (n < 0 || n >= static_cast<int>(sizeof buf)) {
    fputs("fmt buffer overflow\n", stderr);
    exit(3);
  }
  return buf;
}
static std::string arr3(const int16_t* a) { return fmt("[%d, %d, %d]", a[0], a[1], a[2]); }
static std::string arr4(const int16_t* a) { return fmt("[%d, %d, %d, %d]", a[0], a[1], a[2], a[3]); }

static std::string sample_json(const SampleRecord& s) {
  return fmt("{\"t_us\": %u, \"q\": %s, \"acc\": %s, \"gyr\": %s, \"flags\": %u, \"rsv\": %u}", s.t_us, arr4(s.q).c_str(),
             arr3(s.acc).c_str(), arr3(s.gyr).c_str(), s.flags, s.rsv);
}

static SampleRecord make_sample(uint32_t t_us, int variant) {
  SampleRecord s;
  memset(&s, 0, sizeof s);
  s.t_us = t_us;
  switch (variant) {
    case 0:  // identity quaternion, at rest, +1 g on z: lots of zero bytes (COBS stress)
      s.q[0] = 16384;
      s.acc[2] = 1000;
      s.flags = FL_AT_REST;
      break;
    case 1:  // extremes
      s.q[0] = -32768; s.q[1] = 32767; s.q[2] = -1; s.q[3] = 1;
      s.acc[0] = -32768; s.acc[1] = 32767; s.acc[2] = -1;
      s.gyr[0] = 32767; s.gyr[1] = -32768; s.gyr[2] = 256;
      s.flags = FL_ACC_SAT | FL_GYR_SAT;
      s.rsv = 0xA5;
      break;
    default:  // random
      for (auto& v : s.q) v = rnd16();
      for (auto& v : s.acc) v = rnd16();
      for (auto& v : s.gyr) v = rnd16();
      s.flags = static_cast<uint8_t>(rnd() & 7);
      s.rsv = static_cast<uint8_t>(rnd());
      break;
  }
  return s;
}

struct Out {
  std::string node_frames, beacons, samples, statuses, times, cobs, stream_frames;
  std::vector<uint8_t> stream;  // concatenated COBS frames with delimiters
};

static void sep(std::string& s) {
  if (!s.empty()) s += ",\n    ";
}

static void add_stream_frame(Out& o, const uint8_t* dec, size_t len) {
  uint8_t enc[HOST_FRAME_MAX + 8];
  const size_t m = cobs_encode_frame(dec, len, enc, sizeof enc);
  CHECK(m > 1);
  // delimiter only at the end, never inside
  for (size_t i = 0; i + 1 < m; ++i) CHECK(enc[i] != 0);
  CHECK(enc[m - 1] == 0);
  o.stream.insert(o.stream.end(), enc, enc + m);
  sep(o.stream_frames);
  o.stream_frames += "\"" + hex(dec, len) + "\"";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <out.json>\n", argv[0]);
    return 2;
  }
  Out o;

  // CRC check value (SPEC 3 / crc16.h)
  CHECK(crc16("123456789", 9) == 0x29B1);

  // ---- NODE_FRAME, n = 1..4 (+ extra variants) ------------------------------------------------
  struct NfCase { uint8_t node, n, batt, status; int8_t temp; uint16_t seq; uint32_t t_newest; };
  const NfCase nf_cases[] = {
      {0, 1, 0, 0, 0, 0, 0},                              // all-zero fields
      {3, 2, 190, 0x0F, 25, 1234, 12340000u},             // all status bits
      {7, 3, 205, 0x01, -5, 40000, 400000u},
      {14, 4, 255, 0x03, 127, 65535, 4294960000u},        // seq at wrap, t_us near 2^32
      {14, 4, 128, 0x05, -128, 2, 20u},                   // seq wrapped past 0 (frame spans 65535->2)
      {9, 4, 175, 0x0A, 31, 777, 7770000u},
  };
  uint32_t last_sample_t = 0;
  for (const NfCase& c : nf_cases) {
    SampleRecord rec[4];
    for (int i = 0; i < c.n; ++i) {
      // oldest -> newest, 10 ms apart, t wraps mod 2^32
      const uint32_t t = c.t_newest - static_cast<uint32_t>(c.n - 1 - i) * SAMPLE_PERIOD_US;
      rec[i] = make_sample(t, (c.n == 1 && i == 0) ? 0 : (c.node == 14 && i == c.n - 1 ? 1 : 2));
    }
    uint8_t buf[NODE_FRAME_MAX];
    const size_t len = build_node_frame(buf, sizeof buf, c.node, c.seq, c.batt, c.temp, c.status, rec, c.n);
    CHECK(len == node_frame_size(c.n));
    CHECK(len == 8u + 26u * c.n + 2u);
    NodeFrameHeader h;
    const uint8_t* sp = parse_node_frame(buf, len, &h);
    CHECK(sp != nullptr && h.n == c.n && h.seq == c.seq && h.node_id == c.node);
    sep(o.node_frames);
    std::string samples;
    for (int i = 0; i < c.n; ++i) {
      if (i) samples += ", ";
      samples += sample_json(rec[i]);
    }
    o.node_frames += fmt("{\"node_id\": %u, \"seq\": %u, \"n\": %u, \"batt\": %u, \"temp_c\": %d, \"status\": %u, "
                         "\"samples\": [%s], \"hex\": \"%s\"}",
                         c.node, c.seq, c.n, c.batt, c.temp, c.status, samples.c_str(), hex(buf, len).c_str());

    // Receiver path: each sample of the frame becomes a host SAMPLE (seq = newest - (n-1-i)).
    for (int i = 0; i < c.n; ++i) {
      const uint16_t sseq = static_cast<uint16_t>(c.seq - (c.n - 1 - i));
      const int8_t rssi = static_cast<int8_t>(-30 - static_cast<int>(rnd() % 60));
      uint8_t sb[sizeof(HostSample)];
      const size_t sl = build_host_sample(sb, sizeof sb, h, sseq, rec[i], rssi);
      CHECK(sl == 34);
      sep(o.samples);
      o.samples += fmt("{\"node_id\": %u, \"seq\": %u, \"t_us\": %u, \"q\": %s, \"acc\": %s, \"gyr\": %s, \"flags\": %u, "
                       "\"batt\": %u, \"temp_c\": %d, \"rssi\": %d, \"hex\": \"%s\"}",
                       h.node_id, sseq, rec[i].t_us, arr4(rec[i].q).c_str(), arr3(rec[i].acc).c_str(),
                       arr3(rec[i].gyr).c_str(), rec[i].flags, h.batt, h.temp_c, rssi, hex(sb, sl).c_str());
      add_stream_frame(o, sb, sl);
      last_sample_t = rec[i].t_us;
    }
  }
  (void)last_sample_t;

  // ---- BEACON: incl. rsv = time bits 32..39 ------------------------------------------------------
  struct BcCase { uint16_t seq; uint64_t t64; };
  const BcCase bc_cases[] = {
      {0, 0},
      {1, 100000},
      {65535, 0xFFFFFFFFull},                 // low-32 max, epoch 0
      {10, 0x100000000ull},                  // epoch 1, low 0
      {4321, 0x7F89ABCDEFull},               // epoch 0x7F
      {777, 0xFFFFFFFFFFull},                // all 40 bits set
      {42, 0xA500000001ull},
  };
  for (const BcCase& c : bc_cases) {
    uint8_t buf[sizeof(Beacon)];
    const size_t len = build_beacon(buf, sizeof buf, c.seq, c.t64);
    CHECK(len == 14);
    Beacon b;
    CHECK(parse_beacon(buf, len, &b));
    CHECK(beacon_time64(b) == (c.t64 & 0xFFFFFFFFFFull));
    sep(o.beacons);
    o.beacons += fmt("{\"beacon_seq\": %u, \"t64_us\": %llu, \"rsv\": %u, \"t_us\": %u, \"frame_us\": %u, \"slot_us\": %u, "
                     "\"hex\": \"%s\"}",
                     c.seq, static_cast<unsigned long long>(c.t64), b.rsv, b.t_us, b.frame_us, b.slot_us,
                     hex(buf, len).c_str());
  }

  // ---- STATUS: n = 0, 1, 5, 16 -------------------------------------------------------------------
  const uint8_t status_ns[] = {0, 1, 5, 16};
  uint32_t st_t = 1000000;
  for (uint8_t n : status_ns) {
    HostStatusEntry e[TDMA_SLOTS];
    std::string ents;
    for (uint8_t i = 0; i < n; ++i) {
      e[i].node_id = static_cast<uint8_t>(i == 0 ? 0 : (n == 16 ? i : 14 - i));
      e[i].rssi = static_cast<int8_t>(-20 - static_cast<int>(rnd() % 70));
      e[i].rx = static_cast<uint16_t>(i == 0 ? 100 : (rnd() % 120));
      e[i].lost = static_cast<uint16_t>(i == 1 ? 0x0100 : (rnd() % 7));
      e[i].dup = static_cast<uint16_t>(i == 2 ? 65535 : (rnd() % 100));
      if (i) ents += ", ";
      ents += fmt("{\"node_id\": %u, \"rssi\": %d, \"rx\": %u, \"lost\": %u, \"dup\": %u}", e[i].node_id, e[i].rssi, e[i].rx,
                  e[i].lost, e[i].dup);
    }
    uint8_t buf[HOST_STATUS_MAX];
    const size_t len = build_host_status(buf, sizeof buf, st_t, e, n);
    CHECK(len == 8u + 8u * n + 2u);
    sep(o.statuses);
    o.statuses += fmt("{\"t_us\": %u, \"n\": %u, \"rsv\": 0, \"nodes\": [%s], \"hex\": \"%s\"}", st_t, n, ents.c_str(),
                      hex(buf, len).c_str());
    add_stream_frame(o, buf, len);
    st_t += 1000000;
  }

  // ---- TIME -----------------------------------------------------------------------------------
  struct TmCase { uint16_t seq; uint32_t t; };
  const TmCase tm_cases[] = {{0, 0}, {1, 50000}, {0x0100, 0x01000100u}, {65535, 0xFFFFFFFFu}, {31337, 3000000000u}};
  for (const TmCase& c : tm_cases) {
    uint8_t buf[sizeof(HostTime)];
    const size_t len = build_host_time(buf, sizeof buf, c.seq, c.t);
    CHECK(len == 10);
    sep(o.times);
    o.times += fmt("{\"seq\": %u, \"t_us\": %u, \"rsv\": 0, \"hex\": \"%s\"}", c.seq, c.t, hex(buf, len).c_str());
    add_stream_frame(o, buf, len);
  }

  // ---- COBS vectors (raw payload -> encoded incl. delimiter), standalone + edge cases ---------------
  {
    std::vector<std::vector<uint8_t>> raws;
    raws.push_back({0x00});
    raws.push_back({0x00, 0x00});
    raws.push_back({0x11, 0x22, 0x00, 0x33});
    raws.push_back({0x11, 0x22, 0x33, 0x44});
    raws.push_back({0x00, 0x11, 0x00});
    for (size_t run : {253u, 254u, 255u, 508u}) {  // non-zero runs around the 254-byte block limit
      std::vector<uint8_t> r(run);
      for (size_t i = 0; i < run; ++i) r[i] = static_cast<uint8_t>(1 + i % 255);
      raws.push_back(r);
      r.push_back(0x00);
      raws.push_back(r);
    }
    std::vector<uint8_t> big(HOST_FRAME_MAX);
    for (auto& b : big) b = static_cast<uint8_t>(rnd());
    raws.push_back(big);
    for (const auto& r : raws) {
      std::vector<uint8_t> enc(cobs_max_encoded(r.size()) + 1);
      const size_t m = cobs_encode_frame(r.data(), r.size(), enc.data(), enc.size());
      CHECK(m > 0);
      std::vector<uint8_t> dec(r.size() + 4);
      const size_t d = cobs_decode(enc.data(), m - 1, dec.data(), dec.size());
      CHECK(d == r.size() && memcmp(dec.data(), r.data(), r.size()) == 0);
      sep(o.cobs);
      o.cobs += fmt("{\"raw\": \"%s\", \"encoded\": \"%s\"}", hex(r.data(), r.size()).c_str(), hex(enc.data(), m).c_str());
    }
  }

  // ---- assemble ------------------------------------------------------------------------------
  FILE* f = fopen(argv[1], "wb");
  if (!f) {
    perror("fopen");
    return 2;
  }
  fprintf(f, "{\n  \"generator\": \"firmware/tools/vectors/gen_vectors.cpp\",\n");
  fprintf(f, "  \"crc16_check_123456789\": %u,\n", crc16("123456789", 9));
  fprintf(f, "  \"node_frames\": [\n    %s\n  ],\n", o.node_frames.c_str());
  fprintf(f, "  \"beacons\": [\n    %s\n  ],\n", o.beacons.c_str());
  fprintf(f, "  \"samples\": [\n    %s\n  ],\n", o.samples.c_str());
  fprintf(f, "  \"statuses\": [\n    %s\n  ],\n", o.statuses.c_str());
  fprintf(f, "  \"times\": [\n    %s\n  ],\n", o.times.c_str());
  fprintf(f, "  \"cobs\": [\n    %s\n  ],\n", o.cobs.c_str());
  fprintf(f, "  \"stream\": {\n    \"hex\": \"%s\",\n    \"frames\": [\n    %s\n    ]\n  }\n}\n",
          hex(o.stream.data(), o.stream.size()).c_str(), o.stream_frames.c_str());
  fclose(f);
  if (g_fail) {
    fprintf(stderr, "%d self-check failure(s)\n", g_fail);
    return 1;
  }
  fprintf(stderr, "wrote %s\n", argv[1]);
  return 0;
}

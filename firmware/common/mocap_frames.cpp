#include "mocap_frames.h"

#include <string.h>

#include "crc16.h"

namespace mocap {

size_t build_node_frame(uint8_t* out, size_t out_cap, uint8_t node_id, uint16_t seq_newest, uint8_t batt,
                        int8_t temp_c, uint8_t status, const SampleRecord* samples, uint8_t n) {
  if (n < 1 || n > MAX_SAMPLES_PER_FRAME || out == nullptr || samples == nullptr) return 0;
  const size_t total = node_frame_size(n);
  if (out_cap < total) return 0;
  NodeFrameHeader h;
  h.type = TYPE_NODE_FRAME;
  h.node_id = node_id;
  h.seq = seq_newest;
  h.n = n;
  h.batt = batt;
  h.temp_c = temp_c;
  h.status = status;
  memcpy(out, &h, sizeof h);
  memcpy(out + sizeof h, samples, sizeof(SampleRecord) * n);
  return crc16_append(out, sizeof h + sizeof(SampleRecord) * n);
}

const uint8_t* parse_node_frame(const uint8_t* buf, size_t len, NodeFrameHeader* hdr) {
  if (buf == nullptr || len < node_frame_size(1) || len > NODE_FRAME_MAX) return nullptr;
  NodeFrameHeader h;
  memcpy(&h, buf, sizeof h);
  if (h.type != TYPE_NODE_FRAME) return nullptr;
  if (h.n < 1 || h.n > MAX_SAMPLES_PER_FRAME) return nullptr;
  if (len != node_frame_size(h.n)) return nullptr;
  if (h.node_id >= N_SEG) return nullptr;
  if (!crc16_check(buf, len)) return nullptr;
  if (hdr) *hdr = h;
  return buf + sizeof h;
}

size_t build_beacon(uint8_t* out, size_t out_cap, uint16_t beacon_seq, uint64_t t64_us) {
  if (out_cap < sizeof(Beacon)) return 0;
  Beacon b;
  b.type = TYPE_BEACON;
  b.rsv = static_cast<uint8_t>((t64_us >> 32) & 0xFF);
  b.beacon_seq = beacon_seq;
  b.t_us = static_cast<uint32_t>(t64_us);
  b.frame_us = static_cast<uint16_t>(FRAME_US);
  b.slot_us = static_cast<uint16_t>(SLOT_US);
  b.crc16 = 0;
  memcpy(out, &b, sizeof b);
  return crc16_append(out, sizeof b - 2);
}

bool parse_beacon(const uint8_t* buf, size_t len, Beacon* b) {
  if (buf == nullptr || len != sizeof(Beacon) || buf[0] != TYPE_BEACON) return false;
  if (!crc16_check(buf, len)) return false;
  Beacon tmp;
  memcpy(&tmp, buf, sizeof tmp);
  if (tmp.frame_us == 0 || tmp.slot_us == 0) return false;
  if (b) *b = tmp;
  return true;
}

size_t build_host_sample(uint8_t* out, size_t out_cap, const NodeFrameHeader& hdr, uint16_t seq,
                         const SampleRecord& s, int8_t rssi) {
  if (out_cap < sizeof(HostSample)) return 0;
  HostSample h;
  h.type = TYPE_SAMPLE;
  h.node_id = hdr.node_id;
  h.seq = seq;
  h.t_us = s.t_us;
  memcpy(h.q, s.q, sizeof h.q);
  memcpy(h.acc, s.acc, sizeof h.acc);
  memcpy(h.gyr, s.gyr, sizeof h.gyr);
  h.flags = s.flags;
  h.batt = hdr.batt;
  h.temp_c = hdr.temp_c;
  h.rssi = rssi;
  h.crc16 = 0;
  memcpy(out, &h, sizeof h);
  return crc16_append(out, sizeof h - 2);
}

size_t build_host_time(uint8_t* out, size_t out_cap, uint16_t seq, uint32_t t_us) {
  if (out_cap < sizeof(HostTime)) return 0;
  HostTime t;
  t.type = TYPE_TIME;
  t.rsv = 0;
  t.seq = seq;
  t.t_us = t_us;
  t.crc16 = 0;
  memcpy(out, &t, sizeof t);
  return crc16_append(out, sizeof t - 2);
}

size_t build_host_status(uint8_t* out, size_t out_cap, uint32_t t_us, const HostStatusEntry* entries, uint8_t n) {
  if (n > TDMA_SLOTS || out_cap < host_status_size(n) || (n > 0 && entries == nullptr)) return 0;
  HostStatusHeader h;
  h.type = TYPE_STATUS;
  h.n = n;
  h.rsv = 0;
  h.t_us = t_us;
  memcpy(out, &h, sizeof h);
  if (n) memcpy(out + sizeof h, entries, sizeof(HostStatusEntry) * n);
  return crc16_append(out, sizeof h + sizeof(HostStatusEntry) * n);
}

}  // namespace mocap

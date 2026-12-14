#include "rx_dedup.h"

#include <string.h>

#include "mocap_frames.h"

namespace rx {

static inline uint16_t sat_add16(uint16_t a, uint32_t b) {
  const uint32_t s = static_cast<uint32_t>(a) + b;
  return s > 0xFFFF ? 0xFFFF : static_cast<uint16_t>(s);
}

void Dedup::reset() {
  for (auto& n : nodes_) n = NodeStats{};
  invalid_ = 0;
}

int Dedup::onFrame(const uint8_t* data, int len, int8_t rssi, int64_t now_us, ForwardFn fwd, void* ctx) {
  mocap::NodeFrameHeader h;
  const uint8_t* recs = (len > 0) ? mocap::parse_node_frame(data, static_cast<size_t>(len), &h) : nullptr;
  if (!recs) {
    invalid_++;
    // attribute CRC errors to the node if the header looks plausible
    if (len >= 2 && data[0] == mocap::TYPE_NODE_FRAME && data[1] < mocap::N_SEG) nodes_[data[1]].crc_err_total++;
    return -1;
  }
  NodeStats& ns = nodes_[h.node_id];
  const bool stale = !ns.has_last || (now_us - ns.last_rx_us) > NODE_STALE_US;
  const int16_t d_newest = ns.has_last ? mocap::seq_diff(h.seq, ns.last_seq) : 1;
  const bool rebase = stale || d_newest < -BACKWARD_RESET;

  ns.seen = true;
  ns.last_rx_us = now_us;
  ns.rssi_avg = (ns.rx_total == 0 && ns.dup_total == 0) ? rssi : ns.rssi_avg + 0.1f * (rssi - ns.rssi_avg);

  if (!rebase && d_newest <= 0) {
    ns.dup = sat_add16(ns.dup, 1);
    ns.dup_total++;
    return 0;
  }

  int fwd_count = 0;
  for (uint8_t i = 0; i < h.n; ++i) {
    const uint16_t seq = static_cast<uint16_t>(h.seq - (h.n - 1 - i));
    if (!rebase || fwd_count > 0) {
      const int16_t d = mocap::seq_diff(seq, ns.last_seq);
      if (d <= 0) continue;  // already forwarded (redundant copy)
      if (d > 1 && ns.has_last) {
        ns.lost = sat_add16(ns.lost, static_cast<uint32_t>(d - 1));
        ns.lost_total += static_cast<uint32_t>(d - 1);
      }
    }
    mocap::SampleRecord s;
    memcpy(&s, recs + i * sizeof(mocap::SampleRecord), sizeof s);
    if (fwd) fwd(ctx, h, seq, s, rssi);
    ns.last_seq = seq;
    ns.has_last = true;
    ns.rx = sat_add16(ns.rx, 1);
    ns.rx_total++;
    fwd_count++;
  }
  return fwd_count;
}

uint8_t Dedup::snapshot(int64_t now_us, mocap::HostStatusEntry* out, uint8_t max_n) {
  uint8_t n = 0;
  for (uint8_t id = 0; id < mocap::TDMA_SLOTS; ++id) {
    NodeStats& ns = nodes_[id];
    if (!ns.seen) continue;
    if (now_us - ns.last_rx_us <= NODE_REPORT_US && n < max_n) {
      mocap::HostStatusEntry& e = out[n++];
      e.node_id = id;
      const float r = ns.rssi_avg;
      e.rssi = static_cast<int8_t>(r < -128.f ? -128 : (r > 127.f ? 127 : (r >= 0 ? r + 0.5f : r - 0.5f)));
      e.rx = ns.rx;
      e.lost = ns.lost;
      e.dup = ns.dup;
    }
    ns.rx = ns.lost = ns.dup = 0;
  }
  return n;
}

}  // namespace rx

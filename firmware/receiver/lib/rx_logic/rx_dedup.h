// rx_dedup.h -- per-node de-duplication and link statistics (SPEC 5.3, 7).
//
// Every NODE_FRAME carries the 2 new samples plus the 2 previous ones. A sample is forwarded once:
// only seqs newer than the node's last forwarded seq (16-bit serial arithmetic) pass.
//   rx   = unique samples forwarded in the current 1 s window
//   lost = seq gaps (samples never received in any copy) in the window
//   dup  = frames that contained no new sample (true duplicates, not the designed redundancy)
// Hardware-independent.
#pragma once

#include <stdint.h>

#include "mocap_proto.h"

namespace rx {

constexpr int64_t NODE_STALE_US = 2000000;   // node silent this long: next frame re-bases (no loss counted)
constexpr int16_t BACKWARD_RESET = 200;      // seq more than 2 s behind: receiver/node restart -> re-base
constexpr int64_t NODE_REPORT_US = 5000000;  // nodes seen within 5 s appear in STATUS

struct NodeStats {
  bool seen = false;
  bool has_last = false;
  uint16_t last_seq = 0;
  int64_t last_rx_us = 0;
  float rssi_avg = 0;   // EWMA of RSSI (dBm), reported in STATUS
  uint16_t rx = 0, lost = 0, dup = 0;  // window counters
  uint32_t rx_total = 0, lost_total = 0, dup_total = 0, crc_err_total = 0;
};

using ForwardFn = void (*)(void* ctx, const mocap::NodeFrameHeader& hdr, uint16_t seq, const mocap::SampleRecord& s,
                           int8_t rssi);

class Dedup {
 public:
  void reset();
  // Parses + validates a raw ESP-NOW payload and forwards new samples. Returns the number of samples
  // forwarded, or -1 if the frame was invalid (bad CRC / malformed).
  int onFrame(const uint8_t* data, int len, int8_t rssi, int64_t now_us, ForwardFn fwd, void* ctx);
  // Fills up to max_n STATUS entries for nodes seen within NODE_REPORT_US and clears the window
  // counters. Returns n.
  uint8_t snapshot(int64_t now_us, mocap::HostStatusEntry* out, uint8_t max_n);
  const NodeStats& node(uint8_t id) const { return nodes_[id]; }
  uint32_t invalidFrames() const { return invalid_; }

 private:
  NodeStats nodes_[mocap::TDMA_SLOTS];
  uint32_t invalid_ = 0;
};

}  // namespace rx

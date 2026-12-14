// sample_ring.h -- produced 10 ms samples and NODE_FRAME assembly with redundancy (SPEC 5.1).
// Not thread-safe by itself: on target the producer (IMU task) and consumer (TX timer) wrap the
// calls in a spinlock critical section.
#pragma once

#include <stdint.h>

#include "mocap_proto.h"
#include "node_config.h"

namespace node {

class SampleRing {
 public:
  void clear() {
    count_ = 0;
    head_ = 0;
  }
  void push(uint16_t seq, const mocap::SampleRecord& r) {
    seq_[head_] = seq;
    rec_[head_] = r;
    head_ = (head_ + 1) % SAMPLE_RING;
    if (count_ < SAMPLE_RING) count_++;
  }

  // Copies the newest run of consecutive seqs (at most max_n, oldest -> newest) into out[].
  // Returns n (0 if empty); *seq_newest receives the newest seq.
  uint8_t collect(mocap::SampleRecord* out, uint8_t max_n, uint16_t* seq_newest) const {
    if (count_ == 0 || max_n == 0) return 0;
    int idx[mocap::MAX_SAMPLES_PER_FRAME];
    const int newest = (head_ + SAMPLE_RING - 1) % SAMPLE_RING;
    int n = 1;
    idx[0] = newest;
    if (max_n > mocap::MAX_SAMPLES_PER_FRAME) max_n = mocap::MAX_SAMPLES_PER_FRAME;
    while (n < max_n && n < count_) {
      const int prev = (newest + SAMPLE_RING - n) % SAMPLE_RING;
      if (static_cast<uint16_t>(seq_[prev] + n) != seq_[newest]) break;  // gap: stop the run
      idx[n++] = prev;
    }
    for (int i = 0; i < n; ++i) out[i] = rec_[idx[n - 1 - i]];
    *seq_newest = seq_[newest];
    return static_cast<uint8_t>(n);
  }

 private:
  mocap::SampleRecord rec_[SAMPLE_RING];
  uint16_t seq_[SAMPLE_RING] = {};
  int head_ = 0;
  int count_ = 0;
};

// TDMA: next TX instant (receiver time) strictly after `now_remote` for node `id`:
// t mod frame_us == id * slot_us + guard (SPEC 5.2).
inline int64_t tdma_next_tx(int64_t now_remote, uint8_t id, uint32_t frame_us = mocap::FRAME_US,
                            uint32_t slot_us = mocap::SLOT_US, uint32_t guard_us = mocap::GUARD_US) {
  const int64_t phase = static_cast<int64_t>(id) * slot_us + guard_us;
  int64_t base = now_remote - (now_remote % static_cast<int64_t>(frame_us));
  int64_t t = base + phase;
  while (t <= now_remote) t += frame_us;
  return t;
}

// Grid index / seq for a sample instant (receiver time, multiple of SAMPLE_PERIOD_US).
inline uint16_t grid_seq(int64_t t_remote) { return static_cast<uint16_t>((t_remote / mocap::SAMPLE_PERIOD_US) & 0xFFFF); }

}  // namespace node

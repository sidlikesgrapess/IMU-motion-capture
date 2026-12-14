// spsc_ring.h -- lock-free single-producer / single-consumer ring buffer (fixed capacity, no heap).
// One task (or callback) pushes, exactly one other task pops. Safe across the two ESP32 cores:
// the indices are std::atomic with acquire/release ordering, the slot data is published by the
// release store of `head_`.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <atomic>

namespace mocap {

template <typename T, size_t N>
class SpscRing {
  static_assert(N >= 2 && (N & (N - 1)) == 0, "N must be a power of two");

 public:
  // Producer side. Returns false (and drops) when full.
  bool push(const T& v) {
    const uint32_t h = head_.load(std::memory_order_relaxed);
    const uint32_t t = tail_.load(std::memory_order_acquire);
    if (h - t >= N) return false;
    buf_[h & (N - 1)] = v;
    head_.store(h + 1, std::memory_order_release);
    return true;
  }
  // Producer side, zero-copy: reserve a slot, fill it, then commit().
  T* reserve() {
    const uint32_t h = head_.load(std::memory_order_relaxed);
    const uint32_t t = tail_.load(std::memory_order_acquire);
    if (h - t >= N) return nullptr;
    return &buf_[h & (N - 1)];
  }
  void commit() { head_.store(head_.load(std::memory_order_relaxed) + 1, std::memory_order_release); }

  // Consumer side.
  bool pop(T* out) {
    const uint32_t t = tail_.load(std::memory_order_relaxed);
    const uint32_t h = head_.load(std::memory_order_acquire);
    if (h == t) return false;
    *out = buf_[t & (N - 1)];
    tail_.store(t + 1, std::memory_order_release);
    return true;
  }
  // Consumer side, zero-copy: peek the oldest element, then release().
  const T* peek() const {
    const uint32_t t = tail_.load(std::memory_order_relaxed);
    const uint32_t h = head_.load(std::memory_order_acquire);
    if (h == t) return nullptr;
    return &buf_[t & (N - 1)];
  }
  void release() { tail_.store(tail_.load(std::memory_order_relaxed) + 1, std::memory_order_release); }

  size_t size() const { return head_.load(std::memory_order_acquire) - tail_.load(std::memory_order_acquire); }
  static constexpr size_t capacity() { return N; }

 private:
  T buf_[N];
  std::atomic<uint32_t> head_{0};
  std::atomic<uint32_t> tail_{0};
};

}  // namespace mocap

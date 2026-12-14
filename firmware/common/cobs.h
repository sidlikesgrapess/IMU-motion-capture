// cobs.h -- Consistent Overhead Byte Stuffing (Cheshire & Baker), 0x00 frame delimiter (SPEC 5.3).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace mocap {

// Worst-case encoded size (without the trailing 0x00 delimiter).
constexpr size_t cobs_max_encoded(size_t len) { return len + len / 254 + 1; }

// Encodes `len` bytes into `out` (capacity `out_cap`). Does NOT append the 0x00 delimiter.
// Returns the encoded length, or 0 if `out_cap` is too small.
size_t cobs_encode(const uint8_t* in, size_t len, uint8_t* out, size_t out_cap);

// Encodes and appends the 0x00 delimiter. Returns the total bytes written or 0 on overflow.
size_t cobs_encode_frame(const uint8_t* in, size_t len, uint8_t* out, size_t out_cap);

// Decodes one COBS block (without delimiter). Returns decoded length, or 0 on malformed input /
// overflow (an empty payload also returns 0; protocol frames are never empty).
size_t cobs_decode(const uint8_t* in, size_t len, uint8_t* out, size_t out_cap);

}  // namespace mocap

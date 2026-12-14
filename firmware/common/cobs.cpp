#include "cobs.h"

namespace mocap {

size_t cobs_encode(const uint8_t* in, size_t len, uint8_t* out, size_t out_cap) {
  if (out_cap < cobs_max_encoded(len)) {
    // Exact size may still fit, but keep the check simple and safe: require worst case.
    return 0;
  }
  size_t code_idx = 0;  // where the current block's code byte goes
  size_t o = 1;
  uint8_t code = 1;
  for (size_t i = 0; i < len; ++i) {
    if (in[i] == 0) {
      out[code_idx] = code;
      code_idx = o++;
      code = 1;
    } else {
      out[o++] = in[i];
      ++code;
      if (code == 0xFF && i + 1 < len) {  // canonical: no empty trailing block after a 254-run
        out[code_idx] = code;
        code_idx = o++;
        code = 1;
      }
    }
  }
  out[code_idx] = code;
  return o;
}

size_t cobs_encode_frame(const uint8_t* in, size_t len, uint8_t* out, size_t out_cap) {
  if (out_cap < cobs_max_encoded(len) + 1) return 0;
  const size_t n = cobs_encode(in, len, out, out_cap - 1);
  if (n == 0) return 0;
  out[n] = 0x00;
  return n + 1;
}

size_t cobs_decode(const uint8_t* in, size_t len, uint8_t* out, size_t out_cap) {
  size_t i = 0, o = 0;
  while (i < len) {
    const uint8_t code = in[i++];
    if (code == 0) return 0;  // delimiter inside a block: malformed
    for (uint8_t k = 1; k < code; ++k) {
      if (i >= len || in[i] == 0 || o >= out_cap) return 0;
      out[o++] = in[i++];
    }
    if (code != 0xFF && i < len) {
      if (o >= out_cap) return 0;
      out[o++] = 0;
    }
  }
  return o;
}

}  // namespace mocap

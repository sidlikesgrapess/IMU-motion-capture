#include "crc16.h"

namespace mocap {

namespace {
struct Crc16Table {
  uint16_t t[256];
  constexpr Crc16Table() : t() {
    for (int i = 0; i < 256; ++i) {
      uint16_t c = static_cast<uint16_t>(i << 8);
      for (int b = 0; b < 8; ++b) c = (c & 0x8000) ? static_cast<uint16_t>((c << 1) ^ 0x1021) : static_cast<uint16_t>(c << 1);
      t[i] = c;
    }
  }
};
constexpr Crc16Table kTable{};
}  // namespace

uint16_t crc16_update(uint16_t crc, const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (len--) crc = static_cast<uint16_t>((crc << 8) ^ kTable.t[((crc >> 8) ^ *p++) & 0xFF]);
  return crc;
}

size_t crc16_append(uint8_t* buf, size_t len) {
  const uint16_t c = crc16(buf, len);
  buf[len] = static_cast<uint8_t>(c & 0xFF);
  buf[len + 1] = static_cast<uint8_t>(c >> 8);
  return len + 2;
}

bool crc16_check(const uint8_t* buf, size_t total_len) {
  if (total_len < 2) return false;
  const uint16_t c = crc16(buf, total_len - 2);
  return buf[total_len - 2] == static_cast<uint8_t>(c & 0xFF) && buf[total_len - 1] == static_cast<uint8_t>(c >> 8);
}

}  // namespace mocap

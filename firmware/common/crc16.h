// crc16.h -- CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, xorout 0).
// Check value: crc16("123456789") == 0x29B1. Appended little-endian after the covered bytes (SPEC 3).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace mocap {

constexpr uint16_t CRC16_INIT = 0xFFFF;

// Continue a CRC over `len` more bytes (table-driven, 512 B table in flash/rodata).
uint16_t crc16_update(uint16_t crc, const void* data, size_t len);

inline uint16_t crc16(const void* data, size_t len) { return crc16_update(CRC16_INIT, data, len); }

// Computes the CRC over buf[0 .. len-1] and writes it little-endian to buf[len], buf[len+1].
// Returns the total length (len + 2).
size_t crc16_append(uint8_t* buf, size_t len);

// True if the last two bytes of buf[0 .. total_len-1] are the little-endian CRC of the rest.
bool crc16_check(const uint8_t* buf, size_t total_len);

}  // namespace mocap

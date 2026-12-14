// mocap_frames.h -- build / validate the SPEC 5.1-5.3 frames. Pure functions, no hardware.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "mocap_proto.h"

namespace mocap {

// ---- NODE_FRAME -----------------------------------------------------------------------------
// Builds a NODE_FRAME carrying `n` (1..4) samples ordered oldest -> newest. `seq_newest` is the seq
// of samples[n-1]. Returns the frame length (8 + 26 n + 2) or 0 on bad arguments.
size_t build_node_frame(uint8_t* out, size_t out_cap, uint8_t node_id, uint16_t seq_newest, uint8_t batt,
                        int8_t temp_c, uint8_t status, const SampleRecord* samples, uint8_t n);

// Validates type, length consistency (len == 8 + 26 n), n in 1..4, node_id < N_SEG (15) and CRC.
// On success copies the header to *hdr and returns a pointer to the first sample record inside
// `buf` (records are unaligned -- copy with memcpy before using the fields). Returns nullptr on error.
const uint8_t* parse_node_frame(const uint8_t* buf, size_t len, NodeFrameHeader* hdr);

// ---- BEACON ---------------------------------------------------------------------------------
// Builds a 14-byte BEACON for receiver time `t64_us` (low 32 bits -> t_us, bits 32..39 -> rsv).
size_t build_beacon(uint8_t* out, size_t out_cap, uint16_t beacon_seq, uint64_t t64_us);
bool parse_beacon(const uint8_t* buf, size_t len, Beacon* b);
// Reconstructs the 40-bit receiver time from a parsed beacon.
inline uint64_t beacon_time64(const Beacon& b) { return (static_cast<uint64_t>(b.rsv) << 32) | b.t_us; }

// ---- Host frames (decoded form, CRC included; COBS-encode separately) -----------------------
size_t build_host_sample(uint8_t* out, size_t out_cap, const NodeFrameHeader& hdr, uint16_t seq,
                         const SampleRecord& s, int8_t rssi);
size_t build_host_time(uint8_t* out, size_t out_cap, uint16_t seq, uint32_t t_us);
size_t build_host_status(uint8_t* out, size_t out_cap, uint32_t t_us, const HostStatusEntry* entries, uint8_t n);

// ---- Helpers --------------------------------------------------------------------------------
// Signed distance a - b in 16-bit serial-number arithmetic (RFC 1982 style), range -32768..32767.
inline int16_t seq_diff(uint16_t a, uint16_t b) { return static_cast<int16_t>(static_cast<uint16_t>(a - b)); }

}  // namespace mocap

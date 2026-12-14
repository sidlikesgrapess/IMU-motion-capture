// mocap_proto.h -- wire protocol shared by node, receiver and off-target tests.
// Binding definition: SPEC.md section 5.1-5.3. All multi-byte fields little-endian, structs packed.
// (ESP32 and x86 are both little-endian, so the packed structs are the wire image directly; the
// static_asserts below pin the sizes and the endianness assumption.)
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "mocap_proto.h assumes a little-endian target"
#endif

#define MOCAP_PACKED __attribute__((packed))

namespace mocap {

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------
constexpr uint8_t N_SEG = 15;            // node ids 0..14
constexpr uint8_t TDMA_SLOTS = 16;       // slot 15 spare (used by the receiver for BEACON TX)
constexpr uint8_t NODE_ID_INVALID = 0xFF;

constexpr uint8_t TYPE_NODE_FRAME = 0x01;
constexpr uint8_t TYPE_BEACON = 0x02;
constexpr uint8_t TYPE_SAMPLE = 0x10;
constexpr uint8_t TYPE_STATUS = 0x11;
constexpr uint8_t TYPE_TIME = 0x12;

constexpr uint32_t SAMPLE_PERIOD_US = 10000;   // synced 10 ms sample grid
constexpr uint32_t FRAME_US = 20000;           // TDMA frame
constexpr uint32_t SLOT_US = 1250;             // TDMA slot
constexpr uint32_t GUARD_US = 100;             // TX offset inside the slot
constexpr uint32_t BEACON_PERIOD_US = 100000;  // receiver beacon period
constexpr uint32_t TIME_PERIOD_US = 50000;     // receiver TIME frame period
constexpr uint32_t STATUS_PERIOD_US = 1000000; // receiver STATUS period
constexpr uint8_t BEACON_SLOT = 15;            // receiver transmits BEACONs in the spare slot

constexpr uint8_t MAX_SAMPLES_PER_FRAME = 4;   // 2 new + 2 previous
constexpr uint32_t UART_BAUD = 921600;

// NODE_FRAME.status bits
constexpr uint8_t ST_TIME_SYNCED = 1u << 0;
constexpr uint8_t ST_GYRO_BIAS_VALID = 1u << 1;
constexpr uint8_t ST_ACCEL_CAL = 1u << 2;
constexpr uint8_t ST_GYRO_SCALE_CAL = 1u << 3;

// SampleRecord.flags bits
constexpr uint8_t FL_AT_REST = 1u << 0;
constexpr uint8_t FL_ACC_SAT = 1u << 1;
constexpr uint8_t FL_GYR_SAT = 1u << 2;

// Scalings
constexpr float Q14_SCALE = 16384.0f;  // quaternion Q14
constexpr float ACC_LSB_MG = 1.0f;     // acc: 1 mg / LSB
constexpr float GYR_LSB_DPS = 0.1f;    // gyr: 0.1 dps / LSB
constexpr uint32_t BATT_LSB_MV = 20;   // batt: 20 mV / LSB

// ---------------------------------------------------------------------------------------------
// 5.1 NODE_FRAME (node -> receiver, ESP-NOW broadcast)
// ---------------------------------------------------------------------------------------------
struct MOCAP_PACKED SampleRecord {
  uint32_t t_us;   // receiver-synced time of the sample instant (multiple of 10 000 us, low 32 bits)
  int16_t q[4];    // w,x,y,z Q14, sensor -> Wi
  int16_t acc[3];  // mg, calibrated specific force, sensor frame, mean over the 10 ms interval
  int16_t gyr[3];  // 0.1 dps, calibrated, sensor frame, mean over the interval
  uint8_t flags;   // FL_*
  uint8_t rsv;
};
static_assert(sizeof(SampleRecord) == 26, "sample record must be 26 B");

struct MOCAP_PACKED NodeFrameHeader {
  uint8_t type;     // TYPE_NODE_FRAME
  uint8_t node_id;  // 0..14
  uint16_t seq;     // seq of the newest sample
  uint8_t n;        // 1..4, oldest -> newest
  uint8_t batt;     // 20 mV / LSB
  int8_t temp_c;    // IMU die temperature
  uint8_t status;   // ST_*
};
static_assert(sizeof(NodeFrameHeader) == 8, "node frame header must be 8 B");

constexpr size_t node_frame_size(uint8_t n) { return sizeof(NodeFrameHeader) + 26u * n + 2u; }
constexpr size_t NODE_FRAME_MAX = node_frame_size(MAX_SAMPLES_PER_FRAME);
static_assert(NODE_FRAME_MAX == 114, "max node frame must be 114 B");

// Full-size image (for buffers). Only the first node_frame_size(n) bytes go on the air; the CRC is
// written directly after the last sample (offset 8 + 26 n), not into `crc_max`.
struct MOCAP_PACKED NodeFrameMax {
  NodeFrameHeader h;
  SampleRecord s[MAX_SAMPLES_PER_FRAME];
  uint16_t crc_max;
};
static_assert(sizeof(NodeFrameMax) == 114, "NodeFrameMax must be 114 B");

// ---------------------------------------------------------------------------------------------
// 5.2 BEACON (receiver -> nodes, ESP-NOW broadcast, every 100 ms)
// ---------------------------------------------------------------------------------------------
struct MOCAP_PACKED Beacon {
  uint8_t type;         // TYPE_BEACON
  uint8_t rsv;          // SPEC: reserved. This firmware puts bits 32..39 of the receiver esp_timer here
                        // ("epoch") so nodes agree on the 64-bit grid across the 2^32 us wrap
                        // (2^32 is not a multiple of 20 000). See docs/notes/firmware.md.
  uint16_t beacon_seq;
  uint32_t t_us;        // receiver esp_timer low 32 bits at TX
  uint16_t frame_us;    // 20000
  uint16_t slot_us;     // 1250
  uint16_t crc16;
};
static_assert(sizeof(Beacon) == 14, "BEACON must be 14 B");

// ---------------------------------------------------------------------------------------------
// 5.3 Receiver -> host (COBS framed, 0x00 delimiter)
// ---------------------------------------------------------------------------------------------
struct MOCAP_PACKED HostSample {
  uint8_t type;  // TYPE_SAMPLE
  uint8_t node_id;
  uint16_t seq;
  uint32_t t_us;
  int16_t q[4];
  int16_t acc[3];
  int16_t gyr[3];
  uint8_t flags;
  uint8_t batt;
  int8_t temp_c;
  int8_t rssi;
  uint16_t crc16;
};
static_assert(sizeof(HostSample) == 34, "SAMPLE must be 34 B");

struct MOCAP_PACKED HostStatusHeader {
  uint8_t type;  // TYPE_STATUS
  uint8_t n;
  uint16_t rsv;
  uint32_t t_us;
};
static_assert(sizeof(HostStatusHeader) == 8, "STATUS header must be 8 B");

struct MOCAP_PACKED HostStatusEntry {
  uint8_t node_id;
  int8_t rssi;
  uint16_t rx;    // unique samples forwarded in the last 1 s
  uint16_t lost;  // seq gaps in the last 1 s
  uint16_t dup;   // frames that carried no new sample in the last 1 s
};
static_assert(sizeof(HostStatusEntry) == 8, "STATUS entry must be 8 B");

constexpr size_t host_status_size(uint8_t n) { return sizeof(HostStatusHeader) + 8u * n + 2u; }
constexpr size_t HOST_STATUS_MAX = host_status_size(TDMA_SLOTS);

struct MOCAP_PACKED HostTime {
  uint8_t type;  // TYPE_TIME
  uint8_t rsv;
  uint16_t seq;
  uint32_t t_us;  // receiver time when the frame was written to the UART
  uint16_t crc16;
};
static_assert(sizeof(HostTime) == 10, "TIME must be 10 B");

// Largest decoded host frame, and its worst-case COBS size (+ delimiter).
constexpr size_t HOST_FRAME_MAX = HOST_STATUS_MAX;

}  // namespace mocap

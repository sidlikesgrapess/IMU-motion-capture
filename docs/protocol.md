# Wire formats and log format

Byte-level reference for everything the host exchanges.  SPEC.md section 5 is the normative
source; this file is the implementation view and mirrors `host/mocap/protocol.py` and
`host/mocap/logfmt.py`.  All multi-byte integers and floats are **little-endian**, structs are
packed (no padding).  The field tables under "Tables" are generated from the code by
`mocap.protocol.protocol_doc_markdown()` (regenerate rather than hand-edit them).

## Conventions

* Quaternions are Hamilton, order (w, x, y, z), meaning local -> world.
* World W is Z-up, subject faces -Y (SPEC 3).  Phone AR worlds are Y-up and are converted at
  ingestion with `(x, y, z) -> (x, -z, y)` (`mocap.math3d.yup_to_zup_*`).
* Node quaternions travel as Q14: `int16 = round(q * 16384)`; decode with `q14_to_float`, which
  renormalises.
* Accelerometer: mg per LSB (1 LSB = 1 mg = 9.80665e-3 m/s^2), sensor frame, +1000 up at rest.
* Gyroscope: 0.1 dps per LSB (`GYR_LSB_RAD_S = radians(0.1)`), sensor frame.
* Battery: 20 mV per LSB.  Temperature: signed int8, deg C.
* Times: `t_us` fields on the node/receiver link are `uint32` microseconds in the receiver clock
  and **wrap every 2^32 us (71.6 min)**; the host unwraps them with `protocol.Unwrapper(32)`.
  Phone times are float64 seconds in the phone clock; host time is
  `time.monotonic_ns() // 1000` (`logfmt.host_time_us()`).

## Framing on the receiver serial link (SPEC 5.3)

Receiver -> host frames are `COBS( payload || crc16 )` followed by one `0x00` delimiter.  The
payload starts with a type byte:

| type | name | size |
|---:|---|---|
| 0x10 | SAMPLE | 34 B |
| 0x11 | STATUS | 8 + 8 n + 2 B |
| 0x12 | TIME | 10 B |

(NODE_FRAME 0x01 and BEACON 0x02 are the ESP-NOW radio frames node <-> receiver; they use the
same CRC but no COBS.)

* CRC: CRC-16/CCITT-FALSE, polynomial 0x1021, init 0xFFFF, no reflection, no final xor
  (check value 0x29B1 for `"123456789"`), appended little-endian as the last two bytes.
* COBS: standard consistent-overhead byte stuffing; the encoded block contains no 0x00.
* `CobsFrameSplitter.feed(chunk)` accepts arbitrary chunks, returns completed, CRC-checked
  frames (COBS-decoded, CRC bytes still attached, ready for `decode_rx_frame`) and counts `frames_ok`, `bad_cobs`, `bad_crc` and `overflow`
  (more than `RX_MAX_ENCODED_LEN` bytes without a delimiter are discarded together with the rest
  up to the next 0x00, where the splitter resyncs).  Empty
  frames (two consecutive delimiters) are ignored silently.

## Phone UDP (SPEC 5.4, 5.5)

* HCAP v2 (296 B) phone -> host, UDP port 39540.
* HPNG (16 B) host -> phone, phone port 39541; the phone answers with HPOG (24 B) to the host's
  port 39540.  The host estimates the phone clock offset NTP-style and keeps the min-RTT sample
  within a sliding window.
* MPOS v1 (488 B) host -> Blender add-on / viz, default 127.0.0.1:39560.  The blendshape block
  is always present (zeros when `MPOS_FLAG_BLENDSHAPES_VALID` is clear), so the packet size is
  fixed.

## Tables

### NODE_FRAME header (type 0x01)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 1 | u8 | type | 0x01 |
| 1 | 1 | u8 | node_id | 0..14 |
| 2 | 2 | u16 | seq | seq of the newest sample |
| 4 | 1 | u8 | n | samples in frame, 1..4, oldest -> newest |
| 5 | 1 | u8 | batt | 20 mV/LSB |
| 6 | 1 | i8 | temp_c | IMU die temperature, deg C |
| 7 | 1 | u8 | status | bit0 synced, bit1 gyro bias valid, bit2 accel cal, bit3 gyro scale cal |

Size of this block: **8 B**.

### NODE_FRAME sample record (n x 26 B, from offset 8)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 4 | u32 | t_us | receiver-synced time of the sample instant |
| 4 | 8 | i16[4] | q | Q14 (w,x,y,z), sensor -> Wi |
| 12 | 6 | i16[3] | acc | mg, sensor frame, +1000 up at rest |
| 18 | 6 | i16[3] | gyr | 0.1 dps/LSB, sensor frame |
| 24 | 1 | u8 | flags | bit0 at_rest, bit1 accel sat, bit2 gyro sat |
| 25 | 1 | u8 | rsv |  |

Size of this block: **26 B**.

### NODE_FRAME trailer (offset 8 + 26 n)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 2 | u16 | crc16 | CRC-16/CCITT-FALSE over all preceding bytes |

Size of this block: **2 B**.

### BEACON (type 0x02, 14 B)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 1 | u8 | type | 0x02 |
| 1 | 1 | u8 | rsv |  |
| 2 | 2 | u16 | beacon_seq |  |
| 4 | 4 | u32 | t_us | receiver esp_timer low 32 bits at TX |
| 8 | 2 | u16 | frame_us | 20000 |
| 10 | 2 | u16 | slot_us | 1250 |
| 12 | 2 | u16 | crc16 |  |

Size of this block: **14 B**.

### SAMPLE (type 0x10, 34 B)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 1 | u8 | type | 0x10 |
| 1 | 1 | u8 | node_id |  |
| 2 | 2 | u16 | seq |  |
| 4 | 4 | u32 | t_us | receiver time |
| 8 | 8 | i16[4] | q | Q14 |
| 16 | 6 | i16[3] | acc | mg |
| 22 | 6 | i16[3] | gyr | 0.1 dps |
| 28 | 1 | u8 | flags |  |
| 29 | 1 | u8 | batt | 20 mV/LSB |
| 30 | 1 | i8 | temp_c |  |
| 31 | 1 | i8 | rssi | dBm |
| 32 | 2 | u16 | crc16 |  |

Size of this block: **34 B**.

### STATUS header (type 0x11, 8 + 8 n + 2 B)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 1 | u8 | type | 0x11 |
| 1 | 1 | u8 | n | number of node entries |
| 2 | 2 | u16 | rsv |  |
| 4 | 4 | u32 | t_us | receiver time |

Size of this block: **8 B**.

### STATUS node entry (n x 8 B, from offset 8)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 1 | u8 | node_id |  |
| 1 | 1 | i8 | rssi |  |
| 2 | 2 | u16 | rx | unique samples in the last 1 s |
| 4 | 2 | u16 | lost | seq gaps |
| 6 | 2 | u16 | dup |  |

Size of this block: **8 B**.

### TIME (type 0x12, 10 B)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 1 | u8 | type | 0x12 |
| 1 | 1 | u8 | rsv |  |
| 2 | 2 | u16 | seq |  |
| 4 | 4 | u32 | t_us | receiver time when written to the UART |
| 8 | 2 | u16 | crc16 |  |

Size of this block: **10 B**.

### HCAP v2 (UDP :39540, 296 B, no CRC)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 4 | 4B | magic | 'HCAP' |
| 4 | 1 | u8 | version | 2 |
| 5 | 1 | u8 | device | 0 iOS/ARKit, 1 Android/ARCore |
| 6 | 1 | u8 | tracking_state | 0 n/a, 1 limited, 2 normal |
| 7 | 1 | u8 | tracking_reason | platform specific, 0 = none |
| 8 | 1 | u8 | flags | bit0 face_tracked, bit1 blendshapes valid |
| 9 | 3 | 3B | pad | 0 |
| 12 | 4 | u32 | seq |  |
| 16 | 8 | f64 | t_phone_s | phone monotonic clock, s |
| 24 | 64 | f32[16] | T_world_phone | column-major, native Y-up AR world |
| 88 | 208 | f32[52] | blendshapes | ARKIT_BLENDSHAPES order; zeros if invalid |

Size of this block: **296 B**.

### HPNG (host -> phone :39541, 16 B)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 4 | 4B | magic | 'HPNG' |
| 4 | 4 | u32 | ping_seq |  |
| 8 | 8 | f64 | t_host_s |  |

Size of this block: **16 B**.

### HPOG (phone -> host, 24 B)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 4 | 4B | magic | 'HPOG' |
| 4 | 4 | u32 | ping_seq |  |
| 8 | 8 | f64 | t_host_s | echo of HPNG |
| 16 | 8 | f64 | t_phone_s | same clock as HCAP t_phone_s |

Size of this block: **24 B**.

### MPOS v1 (UDP 127.0.0.1:39560, 488 B, no CRC)

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 4 | 4B | magic | 'MPOS' |
| 4 | 1 | u8 | version | 1 |
| 5 | 1 | u8 | n_seg | 15 |
| 6 | 1 | u8 | flags | bit0 blendshapes valid |
| 7 | 1 | u8 | rsv |  |
| 8 | 4 | u32 | seq |  |
| 12 | 8 | u64 | t_us | host time |
| 20 | 12 | f32[3] | root_pos | pelvis joint in W, m |
| 32 | 240 | f32[60] | seg_quat | 15 x (w,x,y,z), segment -> W |
| 272 | 8 | f32[2] | contacts | L, R foot |
| 280 | 208 | f32[52] | blendshapes | zeros if flag clear |

Size of this block: **488 B**.

## Session log `.mclg` (SPEC 9.10)

Everything the host ingests is appended to a log with host timestamps so a session can be replayed
bit-exactly.

File header, 16 B (`<4sHHQ`):

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 4 | char[4] | magic | `MCLG` |
| 4 | 2 | u16 | version | 1 |
| 6 | 2 | u16 | rsv | 0 |
| 8 | 8 | u64 | t_start_host_us | host monotonic clock at session start |

Record, 12 B header (`<BBHQ`) followed by `payload_len` bytes:

| offset | size | type | field | notes |
|---:|---:|---|---|---|
| 0 | 1 | u8 | source | see below |
| 1 | 1 | u8 | rsv | 0 |
| 2 | 2 | u16 | payload_len | 0..65535 |
| 4 | 8 | u64 | t_host_us | host receive time (monotonic us) |

| source | payload |
|---:|---|
| 0 | receiver frame after COBS decode, CRC still attached (SAMPLE/STATUS/TIME) |
| 1 | raw HCAP v2 datagram (296 B) |
| 2 | raw HPOG datagram (24 B) |
| 3 | event: UTF-8 JSON object with an `"event"` key (compact, sorted keys) |
| 4 | phone source tag: UTF-8 JSON with an `"event"` key (`"phone_addr"`), written when a phone's source address is first seen |
| 5 | Live Link Face datagram, raw bytes as received on `face.port` (extension of SPEC 5.7; layout in `docs/notes/livelinkface.md`) |

Records are written in arrival order.  A reader tolerates a truncated tail (a crash mid-write):
complete records are returned and `MclgReader.truncated` is set.

## Not covered here

Firmware-side layouts of NODE_FRAME/BEACON are produced by the `firmware/` agent; the host only
decodes NODE_FRAME for the simulator and for tests.

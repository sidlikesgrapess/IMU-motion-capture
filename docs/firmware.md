# Firmware: sensor node and receiver

Firmware for the 15 sensor nodes and the receiver (SPEC.md §2, §5.1–5.3, §6, §7).
Hardware: ESP32 DevKit V1 (ESP32-WROOM-32) for every board, plus an MPU6050 on each node.
Toolchain: PlatformIO with the **pioarduino** platform `55.03.311`, which provides Arduino-ESP32 core
3.3.11 on ESP-IDF 5.5. The release is pinned in both `platformio.ini` files.

```
firmware/
  common/      mocap_proto.h (wire structs + constants), crc16, cobs, mocap_frames (build/parse), spsc_ring.h
  node/        PlatformIO project: src/ (hardware), lib/node_logic (hardware-independent), lib/vqf (vendored VQF, MIT)
  receiver/    PlatformIO project: src/main.cpp (hardware), lib/rx_logic (de-dup + stats)
  .venv/       PlatformIO installation (pip venv), not part of the sources
```

`firmware/common` is linked into both projects as a local library (`lib_deps = mocap_common=symlink://../common`).
Everything in `lib/` and `common/` builds without Arduino. The `native` test environments use those
directories.

## 1. Build, test, flash

```powershell
cd "C:\Users\Siddartha\Desktop\study(fr)\Claude\imu-mocap-suit\firmware"
.\.venv\Scripts\pio.exe run  -d node     -e esp32doit-devkit-v1
.\.venv\Scripts\pio.exe run  -d receiver -e esp32doit-devkit-v1
.\.venv\Scripts\pio.exe test -d node     -e native      # host g++/clang required (llvm-mingw is on PATH here)
.\.venv\Scripts\pio.exe test -d receiver -e native

# flash (COM port from Device Manager; the DevKit's CP2102/CH340 bridge)
.\.venv\Scripts\pio.exe run -d node -e esp32doit-devkit-v1 -t upload --upload-port COM5
.\.venv\Scripts\pio.exe device monitor -b 115200 --port COM5
```

If an upload fails with "Failed to connect", hold **BOOT** while the upload starts. Some DevKit V1 clones
lack the auto-reset circuit.

Extra environment `esp32doit-devkit-v1-syncpulse`: this is the node firmware plus a 1 ms pulse on **GPIO4**
at every full second of synced time. It is meant for measuring inter-node skew on a scope during bring-up
(see §7).

## 2. Wiring

### Node

| Signal | ESP32 DevKit V1 pin | Notes |
|---|---|---|
| MPU6050 VCC | 3V3 | GY-521 boards have their own LDO and also accept 5 V on VCC. 3V3 is fine. |
| MPU6050 GND | GND | |
| MPU6050 SDA | **GPIO21** | I2C at 400 kHz. GY-521 has 4.7–10 kΩ pull-ups on board. |
| MPU6050 SCL | **GPIO22** | |
| MPU6050 INT | **GPIO19** | Data-ready pulse (50 µs, active high, push-pull). **Required**: it drives the IMU task and sample timestamps. |
| MPU6050 AD0 | GND (or open on GY-521) | Address 0x68 |
| Status LED | GPIO2 | The on-board blue LED |
| Battery sense | **GPIO34** (ADC1_CH6, input-only) | Divider from LiPo+ (for example 100 k / 100 k gives ratio 2.0). Set the ratio with `batt_div`. |
| Power | 3V3 pin through a **low-dropout** 3.3 V regulator from the 1S LiPo | See the warning below |

> **Power warning (unverified board variant):** most DevKit V1 boards regulate VIN/5V through an AMS1117-3.3.
> That part has about 1 V of dropout, so it cannot produce 3.3 V from a 3.0–4.2 V LiPo. Feed 3V3 from a
> low-dropout regulator instead (for example ME6211, HT7833 or MCP1825), and never connect the LiPo directly to 3V3.

Mount the MPU6050 rigidly and keep the INT and I2C wires short (under 15 cm).

### Receiver

USB only. UART0 goes through the on-board USB bridge at 921600 8N1 and carries **binary COBS frames only**.
Do not open a text serial monitor and expect readable output from it. The LED is solid while node frames
arrive, blinks at 1 Hz when no node is heard, and blinks fast (10 Hz) if radio init failed.

## 3. Provisioning a node

On a serial monitor at 115200, run these steps in order:

1. `id <n>`: set the node id 0..14, which is the segment index from SPEC §2. It is saved to NVS and applied
   immediately. Until it is set, the LED shows 3 short flashes every 2 s and the node never transmits.
2. Leave the node still for about 5 s. The gyro bias is learned automatically and the console prints
   `gyro bias learned at T C: …`.
3. `cal accel`: place the node still on each of its 6 faces, in any order, for about 2 s each. Every face is
   captured automatically once the node has been still for 1 s, and the console prints which face it got
   (`+Z up (3/6)`). Move the node between placements. When all 6 are captured, bias and scale are
   solved and saved. If the result fails the sanity check (|bias| < 0.25 g, scale 0.9–1.1), nothing is saved.
4. `cal gyroscale [N]` (default N = 5): put the node flat against a reference edge and hold it still. When
   prompted, rotate it **exactly N full turns** about X, return it to the reference and hold still for at
   least 1 s. Repeat for Y and Z. Each axis's scale is `N·360° / measured angle`. The result is rejected if it
   is more than 10 % off, or if another axis rotated by more than 10 % of the target. A turntable or a square
   block against a straight edge gives the best results. One degree of placement error over 5 turns is a
   0.06 % scale error.
5. `status`: check that `accel cal yes` and `gyro scale yes` appear and that the status bits read 0x0E (0x0F once synced).
6. Optional: `batt_div <ratio>` after comparing `status` against a multimeter. Use `chan <1..13>` and then
   `reboot` if the ESP-NOW channel is not 1. The receiver's channel is the build flag `MOCAP_DEFAULT_CHANNEL`
   in `receiver/platformio.ini`.

`cal clear` erases accel cal, gyro scale, rest bias and the temperature table. `cal abort` stops a running procedure.

The gyro bias-vs-temperature table (2 °C bins from −10 to 70 °C) fills itself whenever the node is at rest
for more than 2 s at a new temperature. To fill it on purpose, let a cold node warm up on the table after
power-on. Learned bias is written to NVS at most every 2 minutes to limit flash wear. Explicit calibrations
are written immediately.

## 4. Console commands (node, 115200 baud)

| Command | Effect |
|---|---|
| `id <0..14>` | Set node id (NVS) |
| `cal accel` | Guided 6-position accelerometer calibration |
| `cal gyroscale [N]` | Guided per-axis gyro scale calibration, N turns (default 5) |
| `cal clear` | Erase calibration |
| `cal abort` | Abort a running calibration *(extension)* |
| `status` | IMU, fusion timing, bias, calibration, sync (skew, jitter, rejects), radio counters |
| `stream on\|off` | Print `q w x y z ypr yaw pitch roll rest r` at 50 Hz (M2 tests) |
| `chan <1..13>` | ESP-NOW channel, applied after reboot *(extension)* |
| `batt_div <x>` | Battery divider ratio *(extension)* |
| `reboot`, `help` | *(extensions)* |

## 5. LED codes (GPIO2)

| Pattern | State |
|---|---|
| Solid on | Booting: IMU init and 1 s sample-rate measurement |
| 10 Hz blink | IMU not found or configuration failed (retries every second) |
| 4 Hz blink | Calibration procedure running |
| 3 short flashes every 2 s | Node id not set |
| Double flash every 1 s | Low battery (< 3.40 V; only when a battery is detected, > 2.5 V) |
| 1 Hz blink, 50 % | Unsynced: no beacons or still acquiring, **no transmission** |
| 50 ms flash every 1 s | Synced and streaming |

Priority order: IMU error > calibrating > no id > low battery > unsynced/streaming.

## 6. Timing design

### Time base and sample grid

- The receiver's `esp_timer` (µs since boot) is the master clock. BEACONs carry its low 32 bits in `t_us`.
  They also carry bits 32..39 in the reserved byte (see notes), so every node agrees on the 64-bit value.
- Each node tracks `remote = local + offset + skew·(local − t_ref)` with an alpha-beta filter. Outlier gating
  is adaptive: the gate is 4 × the mean |residual|, clamped to 150–2000 µs. Sync is declared after 5 consecutive
  good beacons and lost after 1 s without an accepted beacon. In simulation, with 250 µs latency, 25 µs
  exponential jitter, 5 % outliers of 1–6 ms and 2 % beacon loss, inter-node agreement is ≤ 24 µs.
- IMU samples (500 Hz, own oscillator) are timestamped from the data-ready interrupt. A PLL in `ImuClock`
  smooths ISR jitter. Timestamps are shifted back by the DLPF group delay (2.0 ms) and mapped to receiver time.
- Output samples sit on the **synced 10 ms grid**: the instant `t_k` is a multiple of 10 000 µs in 64-bit
  receiver time. `acc` and `gyr` are the means of the IMU samples in `(t_k − 10 ms, t_k]`. `q` is the VQF
  orientation after the last sample ≤ `t_k`, extrapolated to `t_k` with that sample's angular rate.
- **`seq` = (t_k / 10 000) mod 65536**, the grid index. All nodes therefore report the same seq for the same
  instant without any coordination, and seq stays continuous across a node reboot or resync.

### TDMA and airtime budget

Frame 20 ms, 16 slots of 1250 µs. Node *i* starts transmitting at `t mod 20000 = i·1250 + 100`. The receiver
transmits its BEACON every 100 ms in the spare slot 15 (`t mod 100000 = 18 850`).

An ESP-NOW frame on air is the 802.11 MAC header (24 B), the action/vendor header (category 1 + OUI 3 +
random 4 = 8 B), the vendor IE header (7 B), the payload and the FCS (4 B). That is payload + 43 B.

| | NODE_FRAME (n = 4) | BEACON |
|---|---|---|
| Payload | 114 B | 14 B |
| MPDU | 157 B = 1256 bit | 57 B = 456 bit |
| 6 Mbps OFDM (24 bit/symbol): 16 service + 6 tail bits | 54 symbols = 216 µs | 20 symbols = 80 µs |
| + preamble 16 µs + SIGNAL 4 µs + signal extension 6 µs | **242 µs** | **106 µs** |
| + DIFS 28 µs + backoff 0..15 × 9 µs (CWmin, broadcast) | ≤ 405 µs | ≤ 269 µs |
| 1 Mbps DSSS (ESP-NOW default) for comparison | 192 + 1256 = 1448 µs (**does not fit a slot**) | |

Worst case at 6 Mbps is 405 µs of the 1150 µs available after the guard. That leaves about 700 µs for slot
timer jitter and sync error. Channel occupancy is 15 × 242 µs / 20 ms ≈ 18 %. Broadcast frames are not
ACKed or retried. Redundancy comes from each frame carrying the 2 previous samples.

The rate is set with `esp_now_set_peer_rate_config()` on the broadcast peer (IDF 5.x API:
`phymode = WIFI_PHY_MODE_11G, rate = WIFI_PHY_RATE_6M`). If that call fails, the code falls back to the
deprecated `esp_wifi_config_espnow_rate()`, and `status` shows `rate_api=FALLBACK`.

### Receiver → host UART budget

15 nodes × 100 samples/s × (34 B + 1 COBS + 1 delimiter) = 54 000 B/s. TIME frames add 20 × 12 B and STATUS
adds ≤ 140 B/s. The total is about 54.4 kB/s, or 59 % of 921600 8N1 (92 160 B/s). The receiver keeps a
16 KB UART TX buffer. If that buffer is full it drops whole frames (counted) instead of blocking.

## 7. Hardware bring-up checklist

### M2: single node (acceptance: static yaw drift < 1°/min, 90° turns read 90 ± 2°)

- [ ] Boot banner on 115200. `status` reports `imu ok who=0x68` (or a clone id) and `period ≈ 2000 us`. A value
      within ±3 % is fine. **Exactly 2000.00 means no INT pulses were counted**, so check the GPIO19 wiring.
- [ ] `status` after 1 min: `fifo overflows=0`, `errors=0`, `clock_anomalies` small. Fusion time `avg` under
      300 µs/sample. The VQF float build still runs its Butterworth filters in double, which is soft-float on the
      ESP32, so this has to be measured.
- [ ] LED: solid at boot, then 3 flashes (no id). After `id 0`, 1 Hz blink (unsynced, no receiver yet).
- [ ] Still on the table for 5 s: `gyro bias learned …`. `status` shows `rest=1`.
- [ ] `cal accel` passes. Afterwards `stream on`: `q` shows tilt matching gravity, and |acc| at rest
      ≈ 1000 mg on every face (check with the receiver later).
- [ ] `cal gyroscale 5` passes and each scale is within ±3 % of 1.
- [ ] Static drift: `stream on`, node still for 10 min, log yaw. Drift must be < 10° total (< 1°/min).
- [ ] 90° test: put the node against a square edge and rotate in 90° steps (4× = 360°). Each step must read
      90 ± 2° and the full turn 360 ± 2°.
- [ ] Temperature: power on from cold (fridge or outdoors) and leave it still while it warms. `status` should show
      temp-table bins increasing. Repeat the drift test warm.
- [ ] Battery: compare `status` against a multimeter, then set `batt_div`. Low-battery LED appears below 3.40 V.
- [ ] Power-cycle: the calibration survives (`accel cal yes`, `gyro scale yes`, bias valid immediately).

### M3: ESP-NOW chain (acceptance: ≥ 99 % delivery at 100 Hz/node × 15, skew < 1 ms)

- [ ] Flash the receiver. On the host, decode COBS frames at 921600 and check TIME at 20 Hz (seq +1) and STATUS at 1 Hz.
- [ ] One node: `status` shows `sync SYNCED`, `jitter` of a few tens of µs, `rej` small, `rate_api=peer_rate_config`,
      `tx_ok` rising by 50/s, and `stale`/`off_slot` near 0. STATUS shows rx = 100 and lost = 0.
- [ ] Note `rx ts delta min/max` in `status`. If the range is narrow, `rx_ctrl.timestamp` shares the esp_timer
      base and could replace the callback timestamp (see notes).
- [ ] SAMPLE `seq` is identical across nodes for the same `t_us`, and `t_us` steps by exactly 10 000 µs.
- [ ] Skew: flash two nodes with `esp32doit-devkit-v1-syncpulse` and scope GPIO4 on both. The edge offset must be
      < 1 ms (target < 200 µs). Repeat with 15 nodes running.
- [ ] Rate check: if a Wi-Fi sniffer is available (monitor mode, channel 1), confirm 6 Mbps OFDM frames from the
      node MACs. Without one: 15 nodes with 0 % loss is indirect evidence, because at 1 Mbps the slots would collide.
- [ ] 15 nodes for 10 min: STATUS `lost` totals under 1 % of `rx`, and the host sees ≥ 99 % of the expected samples.
- [ ] Unplug the receiver: nodes switch to 1 Hz blink within about 1 s and stop transmitting. Plug it back in:
      they resync within about 1 s, and seq jumps because the receiver time restarted. The host must handle that.
- [ ] Walk 5 m away and around the body (body shadowing). Watch RSSI and loss in STATUS.

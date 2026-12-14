# Firmware notes: deviations, interpretations, unverified assumptions, risks

Status (2026-11-10): both projects build for `esp32doit-devkit-v1` with pioarduino `55.03.311` (Arduino-ESP32
3.3.11 / IDF 5.5) and **0 compiler warnings** under `-Wall`. 34 native unit tests pass (node: proto 10,
timesync 7, pipeline 9; receiver 8). **Nothing has run on hardware.**

## Deviations from SPEC / interpretations the host author must know

1. **BEACON `rsv` carries the receiver time epoch (bits 32..39).** 2^32 µs is not a multiple of the 20 ms TDMA
   frame or the 10 ms grid. If a node only knew the low 32 bits, two nodes that synced on different sides of a
   receiver wrap (every 71.6 min) would disagree on slot phase and seq. Using the reserved byte keeps the
   14-byte layout. Nodes rebuild a 40-bit receiver time from it (12.7 days of uptime before that wraps).
   Beacons never reach the host.
2. **Grid instants are multiples of 10 000 µs in *unwrapped* receiver time.** The u32 `t_us` in SAMPLE is the
   low 32 bits, so after the first wrap `t_us % 10000 != 0`. The host must unwrap `t_us` (SPEC §3 already
   requires that) before relying on the grid. Consecutive samples of a node always differ by exactly 10 000
   (mod 2^32).
3. **`seq` = grid index `(t_k / 10000) mod 65536`**, not a per-node counter. All nodes therefore share seq for the
   same instant, and seq still "increments by 1 per 10 ms" as SPEC §5.1 says. Consequence: when the
   **receiver** reboots, its time restarts and every node's seq jumps. The receiver's de-dup treats a jump of
   more than 2 s backwards as a re-base.
4. **STATUS `dup`** counts *frames that contained no new sample* (true duplicates or late frames). It does not
   count the designed 2-sample redundancy, since that would always be about 100 %. `lost` counts seq gaps not
   recovered by any copy. After a node has been silent for more than 2 s, its first frame re-bases without
   counting loss. STATUS `rssi` is an EWMA (α = 0.1) of per-frame RSSI. STATUS lists nodes heard within the last 5 s.
5. **SAMPLE `gyr`** is the calibrated rate with VQF's residual bias estimate also removed. It is the best bias
   estimate the node has, and it matches what the fusion used.
6. **`at_rest` flag** comes from a variance-type detector on 10 ms block means of raw data (0.5 s window; gyro
   range < 1 dps and accel range < 30 mg per axis; |a| within 0.1 g of 1 g). It works with an unknown bias, which
   matters on first boot when VQF's own rest detector, clipped at 2 dps bias, would never trigger.
7. **Timestamps are shifted by the DLPF group delay** (2.0 ms for DLPF_CFG=1, per the register map table) so
   that `t_us` is the physical instant. A constant offset in this does not matter between nodes, but it does
   matter against phone data.
8. **The receiver has no text console.** UART0 is binary-only, so channel selection is the build flag
   `MOCAP_DEFAULT_CHANNEL`. The node channel is in NVS (`chan`, plus the build-flag default). They must match.
9. Console extensions beyond SPEC §6: `cal abort`, `chan`, `batt_div`, `reboot`, `help`.
10. The beacon timer is an `esp_timer` (hardware-timer based, high resolution) with task dispatch. ISR dispatch
    is not enabled in the precompiled Arduino IDF libraries, and `esp_now_send` must not be called from an ISR anyway.
11. **VQF single precision** (`-DVQF_SINGLE_PRECISION=1`): ESP32 has a single-precision FPU only. VQF still
    runs its Butterworth filter states in `double` (by design, see `vqf.hpp`), which is soft-float. The cost is
    measured live in `status`. In the native tests the float build reads a 90° turn as 89.999°. Vendored from
    github.com/dlaidig/vqf commit `86ba56bdd3158b9b05f9f9fe5596866ba326438c` (`vqf.cpp`, `vqf.hpp`, MIT licence
    in `firmware/node/lib/vqf/LICENSE-MIT.txt`), unmodified.

## Unverified assumptions (need hardware)

- **`esp_now_set_peer_rate_config()` on the broadcast peer actually sets the PHY rate of broadcast frames on a
  classic ESP32.** The API exists in IDF 5.5 and compiles. Its effect on broadcasts is not confirmed. The fallback
  is the deprecated `esp_wifi_config_espnow_rate()`, and `status` shows which path was taken. Verify with a sniffer.
- MPU6050 FIFO write and data-ready pulse happen at the same sample tick, so "newest FIFO sample ↔ latest INT"
  holds. Races are handled by trying both INT candidates and by the PLL rejecting > Ts/2 jumps (`clock_anomalies`).
- Clones: WHO_AM_I 0x70 is treated as MPU6500-like (512 B FIFO, ACCEL_CONFIG2 DLPF, temperature formula
  `/333.87 + 21`). 0x72 and 0x98 are treated as MPU6050 register-compatible. Config registers are read back after
  writing, and `begin()` fails if they differ.
- The ISR-to-task latency is short and stable enough for ImuClock's PLL (gain 0.05, period gain 5e-4).
- Arduino `Wire` at 400 kHz with a 10 ms timeout is reliable enough with short wires. A stuck bus shows up as
  `fifo errors` in `status`. After 50 consecutive failed FIFO reads the IMU is marked not ok (LED fast blink,
  `status` imu FAIL) and every 2 s the bus is recovered (9 SCL clocks + STOP) and the MPU6050 re-initialised.
  Untested on hardware.
- `analogReadMilliVolts()` eFuse calibration is good enough for a 20 mV/LSB battery field.
- Mean beacon RX latency (TX call → RX callback) is the same on all nodes. It cancels between nodes but appears as
  a constant offset against true receiver time. `SYNC_RX_LATENCY_US` (default 0) can compensate once it is measured.
- The DevKit V1 powered from a LiPo needs an LDO into 3V3. The usual on-board AMS1117 cannot regulate from 1S
  (see docs/firmware.md).

## Risks

- **Beacon jitter.** The node timestamps beacons with `esp_timer_get_time()` in the ESP-NOW receive callback
  (WiFi task), and the receiver captures `t_us` just before `esp_now_send()`. Both include scheduling and queueing
  jitter. The filter rejects outliers, and in simulation (25 µs exponential jitter, 5 % outliers of 1–6 ms) gives
  ≤ 24 µs inter-node error. Real jitter is unknown. `status` shows the measured `jitter` and reject counts. Possible
  improvement: use `rx_ctrl->timestamp` (the MAC RX time) if bring-up shows it shares the esp_timer base. The
  diagnostic `rx ts delta` in `status` is there for that check.
- **Slot timing** uses `esp_timer` task dispatch (core 0, priority 22, below the WiFi task). Jitter of a few
  hundred µs still fits, because a slot has about 700 µs of margin at 6 Mbps. A TX that fires outside
  [−200, +600] µs of its slot is skipped (`off_slot` counter).
- **VQF CPU cost** at 500 Hz with soft-float filter states. Estimated tens to roughly 150 µs per sample, which is
  fine, but not measured. If it is too slow: add `VQF_NO_MOTION_BIAS_ESTIMATION` (fewer filters), or run VQF at 250 Hz on pairs of averaged samples.
- **Flash wear** from learned bias: limited to one NVS write per 2 min while at rest. The calibration blob is about 700 B.
- **UART backlog**: TIME `t_us` is stamped when the frame is handed to the UART driver. With a full 16 KB TX
  buffer the real wire time can lag by up to 178 ms. The host's minimum-delay fit (SPEC §5.3) is meant to absorb
  this, and normal load is about 59 % of line rate.
- `status` reads the pipeline's calibration struct without a lock. The values are diagnostic and may be torn
  during an update.
- Installing pioarduino replaced `~/.platformio/packages/framework-arduinoespressif32` (core 2.0.17 → 3.3.11)
  in the user's global PlatformIO directory. Other projects on `platformio/espressif32@7.0.1` will re-download
  their framework on the next build.

## Not implemented / open

- No OTA.
- Receiver-level counters (RX queue drops, UART drops, CRC errors) are kept but not exported: STATUS has no
  field for them, and its `rsv` field is left at 0.
- Accel calibration is bias + per-axis scale only, with no cross-axis misalignment, as SPEC asks.

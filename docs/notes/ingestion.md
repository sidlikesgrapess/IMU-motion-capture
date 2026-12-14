# Host ingestion and time sync

Code: `host/mocap/{timesync,buffers,ingest,io_serial,io_phone,recorder}.py`, `host/tools/record.py`.
Tests: `host/tests/test_{timesync,buffers,ingest,io_serial,io_phone,recorder}.py`.

## Data path

```
 receiver --COBS UART--> SerialReader --\                                   /--> ImuBuffer[node]
                                         >-- sink(source, t_host_us, bytes) --> Ingest.feed ---> PhoneBuffer[device]
 phones  --UDP 39540---> UdpListener  --/        (and Recorder -> .mclg)    \--> ReceiverClock, PhoneClock, events
 phones  <--HPNG-------- Pinger (same socket)
```

Everything upstream of `Ingest.feed(source, t_host_us, payload)` only *timestamps arrival* with the
host monotonic clock (`logfmt.host_time_us`) and hands over the raw bytes. Live recording and log
replay use the identical `Ingest.feed`, so a replayed `.mclg` yields bit-identical buffers
(tested). `Ingest` has no wall clock, no threads and no randomness; "now" is the largest
`t_host_us` fed so far.

## Timestamp assignment policy

* **Receiver samples.** The SAMPLE `t_us` is the receiver time of the sample grid instant, so it
  carries no arrival jitter. The sample is stamped once, `stamp = round(fit(unwrap(t_us)))`,
  where `fit` is a robust linear fit host-vs-receiver over a sliding window of TIME frames
  (0x12, every 50 ms; the arrival time of each TIME frame is the only noisy input). Stamps are
  never revised afterwards.
* **Hold until ready.** With no usable fit (start-up, after a re-lock) samples are *parked* in a
  bounded queue (4096 samples, 2 s of log time) and stamped when the clock is ready (about 0.5 s
  after the first TIME frames). A sample is never stamped with a guess.
* **Plausibility.** A sample whose mapped time is more than 500 ms older than its arrival, or more
  than 5 ms in the future, is parked too (this is what a receiver clock jump looks like before the
  re-lock). After a re-lock parked samples are re-evaluated; those still implausible are dropped
  and counted.
* **Phones.** HCAP `t_phone_s` (AR session seconds) is mapped with a `PhoneClock` fitted on HPNG /
  HPOG exchanges: offset from the exchange with the smallest RTT in the window (min-RTT
  filter), drift from a linear fit. Same hold / plausibility rules (3 s, 512 samples, 1000 ms /
  20 ms). The AR-world epoch at arrival is stored with each phone sample.
* **uint32 wrap.** Receiver `t_us` wraps every 71.6 min. Unwrapping (`unwrap_near`) happens before
  anything else; "multiple of 10000" holds only after unwrapping.
* **No grid snapping.** The 10 ms grid is not used to snap stamps; the fit alone defines them.
* **Monotone stamps.** `MonotonicStamper` clamps tiny backward steps (fit refinements) to keep a
  node's stamps non-decreasing; clamps are counted (`n_clamped`, `max_clamp_us`).
* **Drift sign.** `drift_ppm = d(host)/d(clock) - 1`: a receiver or phone that runs fast reads
  negative.

## Receiver sequence numbers (seq = grid index)

`seq = (t / 10000) mod 65536` is the synced grid index, shared by all nodes for one instant.

* Loss per node is the seq gap, but a gap only counts as loss if it is also consistent in time
  (`abs(elapsed - gap * 10 ms) <= 2 sample periods` and `gap - 1 <= liveness.max_seq_gap`).
  Otherwise it is a *restart* (`SourceStats.restarts`, `node_restart` event) and the baseline is
  re-established, not counted as thousands of lost samples.
* A **receiver reboot** makes every node's seq jump and restarts the receiver time. `Ingest`
  treats the clock re-lock as the cause: on `RELOCKED` it calls `ImuBuffer.rebase_seq()` on every
  buffer *before* flushing parked samples. Result: no loss, no restart (tested, `rebases == 1`).
* A seq jump without a re-lock (single node reboot) produces `node_restart`.
* STATUS `dup` counts frames that carried no new sample (not repeated seq).

## Buffers and interpolation

`ImuBuffer` / `PhoneBuffer` are time-ordered rings (`capacity_s`, about 5 s, 1.25 margin).
`sample_at(t_host_us)`:

* quaternions SLERP (sign-continuous on insert), vectors LERP, flags / tracking / blendshapes
  nearest sample;
* between two samples more than `max_gap_ms` apart: hold the earlier one, then `GAP`;
* beyond the newest sample: zero-order hold up to `max_extrapolation_ms`, then
  `EXTRAPOLATION_LIMIT`, then `STALE` after `stale_ms`; before the oldest: `BEFORE_OLDEST`;
* phone sample pair across an AR-world epoch change: `WORLD_RESET` (earlier sample held within the
  extrapolation limit);
* out-of-order inserts are placed in order (counted `reordered`), duplicates dropped.

`window(t0, t1)` returns the stamped samples (inclusive) for calibration.

**Phone tracking_state.** iOS: ARKit state. Android: 0 when ARCore is not tracking, 1 (limited)
only during the first second after tracking (re)starts. The buffer returns the *nearest* sample's
state (ties to the earlier one) and does not interpret it; the solver decides.

## Accuracy (simulated links, fixed seeds)

Receiver clock, 120 s, 200 us base delay, no re-locks. Error = stamp error minus the base delay.

| drift | TIME-frame jitter | spikes | std (us) | max (us) | estimated drift (ppm) |
|---|---|---|---|---|---|
| 0 ppm | 100 us | - | 3.4 | 28 | +0.1 |
| +50 ppm | 300 us | 2 % | 12.5 | 124 | -47.1 |
| -50 ppm | 300 us | 2 % | 12.3 | 99 | +53.0 |
| +50 ppm | 1 ms | 5 % | 35.2 | 254 | -44.2 |
| +50 ppm | 3 ms | 10 % | 126.5 | 926 | -43.4 |

Test bounds are looser (std < 20 / 40 / 40 / 90 / 300 us). In the harsh cases the drift estimate
is within about 7 ppm of the truth.

Phone clock, 120 s, 50 ppm: with symmetric 800 us jitter, error mean 95 us, std 99 us, max 265 us.
With 6 ms asymmetric return jitter the min-RTT estimator is off by 187 us (plain mean: 2980 us).
A constant path asymmetry is unobservable: bias = (forward - backward) / 2.

End-to-end tests (`test_ingest.py`) assert receiver stamps within 300 us of the true time,
reboot recovery within 400 us, phone stamps within 1.5 ms.

## Layers

* `io_serial.FrameDispatcher` COBS-splits bytes and logs each CRC-valid frame (CRC attached) with
  the read time; `SerialReader` reconnects, resets the splitter on reconnect (a half frame is never
  glued to the next stream), supports `socket://` URLs for the simulator.
* `io_phone.PhoneRouter` classifies datagrams (HCAP 296 B, HPOG 24 B), learns / logs phone
  addresses (a `phone_addr` tag record *before* the datagram record when new or changed).
  HPOG has no device field: the device is the top byte of `ping_seq` (`make_ping_seq`). Pings leave
  from the bound 39540 socket because iOS answers to the HPNG sender address. HPNG `t_host_s` is
  taken immediately before `sendto`.
* `recorder.Recorder` writes the log from all readers through one locked sink and runs a live
  `Ingest` on a bounded queue for statistics (overflow counted, log stays complete).

## Recording and calibration marks

`python host/tools/record.py --out s.mclg --serial COM5 --phone-addr 1=192.168.1.40`.
Keys `n b c p` start a countdown (`--countdown`, default 3 s) then a hold (default
`calibration.still_duration_s`); at the end a log event is written:

```json
{"event":"calib_pose","version":1,"pose":"N","t0_us":123,"t1_us":3123,"index":0}
```

`t0_us` / `t1_us` are host-clock microseconds at the start and end of the hold. Built by
`mocap.calibration.make_calib_event`. `--mark KEY=NAME[:HOLD_S]` replaces the keys,
`--auto-mark KEY@SECONDS` fires marks unattended. `q` or Ctrl-C ends the session.

## Unverified / known limits

* Nothing is hardware-verified: no real receiver, ESP32 nodes or phones were available. Timing is
  verified against simulated links and loopback sockets only.
* The `calib_pose` schema is owned by `mocap/calibration.py`, whose docstring refers to
  `docs/calibration.md`; that file does not exist, so the event schema has not been reconciled with
  a written spec. Pose names are used as typed (SPEC 5.7 uses upper-case `"N"`).
* One phone per device byte; two phones with the same byte share a clock and buffer.
* Hold-until-ready adds about 0.5 s start-up latency before any sample is available.
* Missing samples are zero-order held (bounded), not extrapolated with gyro data.
* The firmware shifts node timestamps by the MPU DLPF group delay (2.0 ms); nodes and phone differ
  by that systematic offset, which ingestion does not correct (a solver / latency-config matter).
* `socket://` reads are drained with a zero-timeout strategy, tested only on loopback and the
  simulator. Real COM-port throughput (15 nodes at 100 Hz) has not been measured.
* Windows quirks handled but only seen in loopback tests: UDP ICMP-unreachable
  (`SIO_UDP_CONNRESET` plus an except clause), and a refused TCP connect takes about 2 s.
* Recording while the machine sleeps or the monotonic clock is paused is not handled.

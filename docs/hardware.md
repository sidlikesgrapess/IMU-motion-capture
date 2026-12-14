# Hardware: bill of materials, wiring, mounting, power

Everything here is a build guide for 15 sensor nodes and one receiver. **Nothing in this file has been
built or measured yet.** Pin assignments and the power warning come from the firmware
(`docs/firmware.md`, `SPEC.md` section 2); part choices, mounting advice and the power budget are
recommendations and estimates. Where a number is an estimate it says so.

## 1. Bill of materials

### Per node (15 needed: ids 0..14)

| Qty | Part | Notes |
| --- | --- | --- |
| 1 | ESP32 DevKit V1 (ESP32-WROOM-32, classic) | 2.4 GHz only. Same board as the receiver. |
| 1 | MPU6050 breakout (GY-521) | I2C only, address 0x68 (AD0 low). Clones that report WHO_AM_I 0x70, 0x72 or 0x98 are accepted. |
| 1 | 1S LiPo, 3.7 V nominal (4.2 V full), 500 to 1000 mAh, with protection circuit | Flat pouch cell that fits the enclosure. Check polarity of the JST plug before connecting. |
| 1 | Low-dropout 3.3 V regulator, at least 300 mA | **Required.** See section 1.1. Examples: ME6211C33, HT7833, MCP1825S-3302 (500 mA). On a small breakout, or SOT-23 soldered to a pad board. |
| 1 | LiPo charger | TP4056 module **with DW01 protection** (USB-C version), or charge the cells externally with a balance charger. One TP4056 per node is simplest, but remember the charge port needs to stay reachable. |
| 1 | Slide or rocker switch | Between LiPo+ and the regulator input. |
| 2 | Resistors, 100 k (1 %) | Battery divider for GPIO34, ratio 2.0 (the firmware default). |
| 1 | Capacitor 100 nF, ceramic | Across the divider midpoint to GND (steadies the ADC). |
| 2 | Capacitors, 1 to 10 uF | Regulator input and output, as the regulator datasheet asks. |
| 1 | Enclosure | Small 3D-printed or project box, see section 4. Aim for under 60 x 35 x 20 mm including the battery. |
| 1 | Strap or band | Elastic with hook-and-loop closure, one per segment (see section 4). |
| | Wire, 26 to 30 AWG, heat shrink | Keep the IMU leads short (see section 3). |

### Receiver (1 needed)

| Qty | Part | Notes |
| --- | --- | --- |
| 1 | ESP32 DevKit V1 | USB only. No IMU, no battery. |
| 1 | USB cable and a free USB port | Good data cable, no hub if you can avoid it (921600 baud, about 59 % of the link). |

### Host and phones

| Part | Notes |
| --- | --- |
| Windows PC, Python 3.11 or newer | The simulator and replay need no hardware. |
| 5 GHz Wi-Fi router | Phones and PC on the **same 5 GHz network**. The ESP-NOW link is on 2.4 GHz channel 1 by default, so keep the router on 5 GHz only for the phone traffic. |
| OnePlus 11 | Chest mount, ARCore, `device = 1`. Chest harness with a phone clamp. |
| iPhone 17 (optional) | Helmet boom, ARKit world + face. Needs a Mac or CI to build the app. |

### 1.1 Why the DevKit's own regulator will not do

Most DevKit V1 boards make 3.3 V from VIN/5V with an AMS1117-3.3. That part drops about 1 V, so it cannot
make 3.3 V from a LiPo (3.0 to 4.2 V). **Do not power the board through VIN from the cell.** Feed the **3V3 pin**
with an LDO that regulates from about 3.5 V input or lower (ME6211, HT7833 and MCP1825 are examples).
Never connect the LiPo directly to 3V3: a full cell is 4.2 V, above the ESP32's 3.6 V limit.

Consequences:

* The LDO is the only thing between the cell and the chip. Use a part rated well above 100 mA (the ESP32
  draws current peaks of several hundred mA while transmitting).
* When the LiPo is below about 3.4 V the LDO output starts to follow the input down. The firmware shows the
  low-battery LED below 3.40 V. Stop using the pack there; the protection circuit cuts at about 2.5 V.
* The 3V3 pin is also the output of the on-board AMS1117. **Switch the LiPo off (or disconnect the LDO) while the USB
  cable is connected**, so that the two regulators do not drive the same rail. Flash and run the serial console from
  USB with the battery path off; use the battery only when the cable is out.

## 2. Pin map (node)

| ESP32 pin | Connects to | Notes |
| --- | --- | --- |
| 3V3 | MPU6050 VCC, and the regulator output | |
| GND | MPU6050 GND, regulator GND, battery divider bottom | |
| GPIO21 | MPU6050 SDA | I2C, 400 kHz. The GY-521 has pull-ups. |
| GPIO22 | MPU6050 SCL | |
| GPIO19 | MPU6050 INT | **Required.** The data-ready pulse drives the sample clock. |
| GPIO34 | Battery divider midpoint | ADC1 channel 6, input only. |
| GPIO2 | on-board LED | Status LED, nothing to wire. |
| GPIO4 | (optional) skew pulse | Only for the `esp32doit-devkit-v1-syncpulse` bring-up build. |
| MPU6050 AD0 | GND (or leave open on a GY-521) | Address 0x68. |

## 3. Wiring per node

```
                         slide switch
 LiPo+ (red) ───────────────/ ──────┬─────────────┬───────── LDO VIN
                                     │             │
                                   100 k         (TP4056 charger across the LiPo, B+/B-)
                                     │
                                     ├───────────────────── ESP32 GPIO34
                                     │            ┐
                                   100 k      100 nF
                                     │            ┘
 LiPo- (black) ──────────────────────┴───────────────────── GND (common)

 LDO VOUT (3.3 V) ──┬── ESP32 3V3 pin
                    └── MPU6050 VCC

 MPU6050:  SDA -> GPIO21,  SCL -> GPIO22,  INT -> GPIO19,  GND -> GND,  AD0 -> GND
```

Notes:

* **Charger:** wire the TP4056 module across the cell (B+ and B-), with the switch **after** the charger node
  so that the pack can charge while the switch is off. Charge with the node switched off. Use a module that
  has over-discharge protection (DW01 and FS8205), or a cell with its own protection board.
* **Battery sense:** with two 100 k resistors the ratio is 2.0, which is the firmware default
  (`MOCAP_BATT_DIVIDER`). A full cell (4.2 V) puts 2.1 V on GPIO34, inside the ADC range of the ESP32 at the default
  attenuation. If your readings are off, measure the pack with a multimeter, compare to `status`, and run
  `batt_div <ratio>` on the node console (saved in NVS). The divider draws about 21 uA at 4.2 V.
* **IMU leads:** SDA, SCL and INT under 15 cm, twisted with GND if longer than 10 cm. Mount the GY-521 rigidly to
  the enclosure (screw or double-sided foam tape that is firm, not squishy). Any wobble of the sensor relative to
  the segment shows up as orientation noise.
* **Orientation of the sensor:** the node can be mounted in any rotation. Calibration works out the
  sensor-to-segment rotation from the N and B/C poses. Keep the board orientation fixed once calibrated.
* **Receiver:** no wiring. Flash it and plug it into the host.

## 4. Enclosure and mounting per segment (dance)

General rules:

* Put the node on the **flat, bony, low-motion** part of the segment, away from large muscles that bulge and
  from loose skin. Skin and cloth movement over bone is the main source of error that the filter cannot remove.
* The strap must be snug enough that the node does not slide or rotate when the limb contracts. Use a pad or foam under the node.
* Keep the battery and switch accessible. Label each node with its id (0..14) on the case.
* The segment map is `SPEC.md` section 2, copied below. The mount column is what the calibration poses assume.
* For dance: no hard edges on the outside of the case, cover the case with a soft sleeve or tape, avoid anything
  that can catch on a partner. Expect hands and feet to take impact, so protect those nodes best.

| id | Segment | Mount | How |
| --- | --- | --- | --- |
| 0 | pelvis | sacrum | Elastic belt, node centred on the sacrum (flat bone just above the tailbone). Under a loose top, or on the outside of a snug waistband. |
| 1 | chest | sternum or upper back | Chest strap or the back of a snug harness. The upper back between the shoulder blades is the quietest spot. A sports-bra style band works well. The OnePlus 11 harness also sits on the chest; keep the two apart. |
| 2 | head | back of helmet or headband | Headband or helmet back, low on the occiput. Not on a loose cap. The iPhone boom, if used, is on the same helmet: tighten the helmet so it does not rock. |
| 3, 4 | L, R thigh | lateral thigh | Wide elastic cuff on the outside of the thigh, mid-thigh, on the flat of the iliotibial band. |
| 5, 6 | L, R shin | front of tibia | Cuff over the flat front of the shin, 10 to 15 cm below the knee. The bone is just under the skin, so use a pad. |
| 7, 8 | L, R upper arm | lateral upper arm | Cuff on the outside of the upper arm, mid-way between shoulder and elbow, away from the biceps bulge. |
| 9, 10 | L, R forearm | dorsal wrist side of the forearm | Cuff on the back of the forearm, a hand-width above the wrist. Watch that the case does not hit the wrist bone. |
| 11, 12 | L, R foot | top of foot or shoe | On the instep or the shoe tongue, with the case strapped over the laces. Ballet or dance shoes: use a thin elastic band round the arch with the node on top. |
| 13, 14 | L, R hand | back of hand | Glove or strap on the back of the hand. Keep it small and light (under about 25 g). Use a fingerless glove or a thin band over the metacarpals. |

Mounting checks before a session:

1. Twist and flex each limb with the node attached. The node should move with the bone, not slide on the skin.
2. Check the strap pressure after warming up and after the first few minutes of dancing, and re-tighten.
3. Keep metal and magnets out. There is no magnetometer, but strong magnets near a node can still upset the IMU and the receiver.
4. Wireless: body shadowing blocks 2.4 GHz. Put the **receiver high and in line of sight** (on a tripod or shelf at head height, a few metres away, not on the floor) and avoid
   covering the node antennas with the body. See the range test in `docs/firmware.md` section 7 (M3).

## 5. Power budget (estimate, not measured)

The nodes keep the radio on all the time: they must receive the 100 ms beacon and transmit in their slot every
20 ms, so there is no modem sleep. Typical ESP32 figures from the datasheet and common measurements, at 240 MHz:

| Item | Current (about) |
| --- | --- |
| ESP32 CPU at 240 MHz with the radio on, receive-mostly | 80 to 100 mA |
| Short transmit bursts (about 242 us every 20 ms, roughly 1.2 % duty) | adds a few mA on average, peaks of 200 to 350 mA |
| MPU6050 | about 4 mA |
| LED flash, divider (21 uA) | under 1 mA |
| LDO quiescent | under 0.1 mA |
| **Total estimate** | **about 90 to 120 mA** |

Runtime at 100 mA:

| Cell | Usable capacity (to about 3.4 V, about 80 %) | Runtime |
| --- | --- | --- |
| 500 mAh | 400 mAh | about 4 h |
| 800 mAh | 640 mAh | about 6 h |
| 1000 mAh | 800 mAh | about 8 h |

Size the cell for the longest rehearsal day plus margin, and charge between sessions. The numbers above are
**estimates**: measure the real current with a USB power meter or a multimeter in series during bring-up
(`docs/firmware.md` section 7), then replace this table. The receiver is powered from the host USB port (about
80 to 100 mA at 5 V).
## 6. Bring-up order

Do these in order. Do not mount 15 nodes before one works. The firmware build, console commands and the
detailed M2/M3 checklists are in `docs/firmware.md`.

1. **Build and flash the firmware** (`docs/firmware.md` section 1). Flash the receiver once, and the node
   firmware on every node.
2. **One node on the bench**, from USB power first (LiPo switched off):
   1. LED solid at boot, then 3 short flashes (no id).
   2. `id 0` on the serial console at 115200. LED: 1 Hz blink (unsynced, no receiver yet).
   3. `status`: `imu ok who=0x68` (or a clone id) and `period` near 2000 us.
   4. Leave still for 5 s: `gyro bias learned`.
3. **Per-node calibration** (`docs/firmware.md` section 3): `cal accel` (6 positions) and `cal gyroscale 5`. Static yaw drift under 1 degree per minute and 90 degree turns reading 90 +/- 2 degrees (milestone M2).
4. **Battery path:** connect the LDO and cell. Verify 3.3 V at the 3V3 pin with a multimeter **before** the board is attached, then check the divider reading in `status` against a multimeter and set `batt_div` if needed. Measure the current.
5. **Receiver and one node together:** the node LED should change from a 1 Hz blink to a short flash every second ("synced and streaming"). Confirm on the host that STATUS and TIME frames arrive. The simplest check is the recorder with no phones:

   ```powershell
   cd host
   .venv\Scripts\python.exe tools\record.py --out ..\logs\bench.mclg --serial COM5 --no-phones --duration 20
   ```

6. **Add nodes gradually** (two, then five, then 15), watching STATUS `lost` and RSSI. Two nodes: scope GPIO4 on the `syncpulse` build to check skew (target under 200 us, requirement under 1 ms). 15 nodes for 10 minutes: loss under 1 % (milestone M3).
7. **Mount the nodes** on the body (section 4) and walk around the receiver's range: 5 m away and around the body.
8. **Phones:** install and test the apps (`android/HeadCapAndroid/README.md`, `ios/HeadCap/README.md`). Both can be skipped; the host runs with either phone, both or neither, but the root position then drifts more without a phone.
9. **Full session:** follow `docs/workflow.md`.

## 7. Known limits

* Node count: TDMA has 16 slots, slot 15 is the beacon slot. 15 nodes is the maximum of this design.
* Receiver channel is a build flag (`MOCAP_DEFAULT_CHANNEL`, default 1). Nodes take it from NVS (`chan`) or the same default. They must match.
* The DevKit V1 variant and the LDO choice are not tested yet. The AMS1117 dropout warning is from the firmware docs and is marked "unverified board variant" there.

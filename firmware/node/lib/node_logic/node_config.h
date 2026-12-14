// node_config.h -- tunables of the node firmware (one place, no magic numbers in the logic).
#pragma once

#include <stdint.h>

namespace node {

// ---- IMU (SPEC 2) ---------------------------------------------------------------------------
constexpr float ACC_LSB_PER_G = 2048.0f;     // +-16 g
constexpr float GYR_LSB_PER_DPS = 16.4f;     // +-2000 dps
constexpr int16_t SAT_THRESHOLD = 32112;     // 98 % of full scale (0.98 * 32768)
constexpr float IMU_NOMINAL_TS_US = 2000.0f; // 500 Hz
// DLPF_CFG=1 group delay (MPU-6000/6050 register map rev 4.2, table for CONFIG): accel 2.0 ms,
// gyro 1.9 ms. Sample timestamps are shifted back by this so they refer to the physical instant.
constexpr int32_t IMU_GROUP_DELAY_US = 2000;

// ---- Processing blocks (rest detection / calibration run on 10 ms blocks of local samples) ---
constexpr int BLOCK_SAMPLES = 5;               // 5 x 2 ms
constexpr int REST_WINDOW_BLOCKS = 50;         // 0.5 s sliding window
constexpr float REST_GYR_RANGE_DPS = 1.0f;     // max-min of block means per axis within window
constexpr float REST_ACC_RANGE_G = 0.03f;      // max-min of block means per axis within window
constexpr float REST_ACC_NORM_TOL_G = 0.10f;   // | |a| - 1 g | tolerance
constexpr float BIAS_LEARN_MIN_REST_S = 2.0f;  // SPEC 6: bias auto-update while at rest > 2 s
constexpr float BIAS_LEARN_COMMIT_EVERY_S = 1.0f;
constexpr float BIAS_LEARN_MAX_TEMP_SPREAD_C = 1.0f; // restart the average if temperature moves
constexpr float GYRO_BIAS_MAX_DPS = 40.0f;     // sanity limit for a learned bias

// ---- Gyro temperature table (SPEC 6: 2 degC bins) -------------------------------------------
constexpr int TEMP_BINS = 40;
constexpr float TEMP_BIN_MIN_C = -10.0f;       // bins cover [-10, 70) degC
constexpr float TEMP_BIN_WIDTH_C = 2.0f;
constexpr uint16_t TEMP_BIN_EWMA_N = 20;       // EWMA weight saturates at 1/20

// ---- Accel 6-position -----------------------------------------------------------------------
constexpr float ACAL_STILL_S = 1.0f;           // still time before a face is captured
constexpr float ACAL_AXIS_MIN_G = 0.8f;        // dominant axis must read > 0.8 g
constexpr float ACAL_OFFAXIS_MAX_G = 0.3f;
constexpr float ACAL_SCALE_MIN = 0.90f, ACAL_SCALE_MAX = 1.10f;
constexpr float ACAL_BIAS_MAX_G = 0.25f;

// ---- Gyro scale (serial-guided N full turns per axis) ----------------------------------------
constexpr int GSCAL_DEFAULT_TURNS = 5;
constexpr float GSCAL_STILL_S = 1.0f;          // still before/after the turns
constexpr float GSCAL_SCALE_MIN = 0.90f, GSCAL_SCALE_MAX = 1.10f;
constexpr float GSCAL_OFFAXIS_MAX_FRAC = 0.10f;
constexpr float GSCAL_MIN_MOTION_DPS = 30.0f;  // motion start detection

// ---- Fusion (VQF, SPEC 6) -------------------------------------------------------------------
constexpr float VQF_TAU_ACC_S = 3.0f;          // VQF default

// ---- Time sync (SPEC 5.2) -------------------------------------------------------------------
constexpr uint32_t SYNC_LOST_TIMEOUT_US = 1000000;  // no accepted beacon for 1 s -> unsynced
constexpr uint8_t SYNC_ACQUIRE_COUNT = 5;           // consecutive good beacons to declare sync
constexpr int32_t SYNC_ACQUIRE_TOL_US = 300;
constexpr float SYNC_ALPHA = 0.20f;                 // offset gain (alpha-beta filter)
constexpr float SYNC_BETA = 0.005f;                 // skew gain (crystal skew changes slowly)
constexpr float SYNC_ALPHA_ACQ = 0.5f;
constexpr float SYNC_BETA_ACQ = 0.10f;
constexpr int32_t SYNC_GATE_MIN_US = 150;
constexpr int32_t SYNC_GATE_MAX_US = 2000;
constexpr float SYNC_GATE_K = 4.0f;                 // gate = K * mean |residual|
constexpr uint8_t SYNC_MAX_REJECTS = 10;            // consecutive rejects -> re-acquire
constexpr float SYNC_MAX_SKEW = 300e-6f;            // +-300 ppm clamp
constexpr int32_t SYNC_RX_LATENCY_US = 0;           // nominal beacon TX->RX callback latency (common to all nodes)

// ---- Output grid / TDMA ---------------------------------------------------------------------
constexpr int SAMPLE_RING = 8;                 // produced samples kept for redundancy
constexpr int GRID_MIN_SAMPLES = 2;            // an interval with fewer IMU samples is not emitted
constexpr int64_t GRID_MAX_JUMP_US = 1000000;  // larger sync jumps re-align the grid without emitting
constexpr uint16_t TX_MAX_STALENESS = 10;      // don't send if the newest sample is > 100 ms old

// ---- Battery / LED --------------------------------------------------------------------------
constexpr float BATT_LOW_V = 3.40f;
constexpr float BATT_PRESENT_MIN_V = 2.5f;     // below this: assume USB power, no battery

}  // namespace node

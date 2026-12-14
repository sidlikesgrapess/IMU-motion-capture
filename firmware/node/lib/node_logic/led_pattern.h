// led_pattern.h -- LED state machine for GPIO2 (SPEC 6: booting, unsynced, streaming, low battery).
#pragma once

#include <stdint.h>

namespace node {

enum class LedState : uint8_t {
  Booting,      // solid on
  ImuError,     // fast blink 10 Hz
  NoId,         // node id not provisioned: 3 short flashes / 2 s
  Unsynced,     // slow blink 1 Hz, 50 %
  Streaming,    // 50 ms heartbeat flash every 1 s
  LowBattery,   // double flash every 1 s (while streaming or unsynced)
  Calibrating,  // 4 Hz blink
};

// Priority: ImuError > Calibrating > NoId > LowBattery > Unsynced/Streaming.
inline LedState led_select(bool booting, bool imu_ok, bool calibrating, bool has_id, bool low_batt, bool synced) {
  if (booting) return LedState::Booting;
  if (!imu_ok) return LedState::ImuError;
  if (calibrating) return LedState::Calibrating;
  if (!has_id) return LedState::NoId;
  if (low_batt) return LedState::LowBattery;
  return synced ? LedState::Streaming : LedState::Unsynced;
}

inline bool led_on(LedState s, uint32_t t_ms) {
  switch (s) {
    case LedState::Booting:
      return true;
    case LedState::ImuError:
      return (t_ms % 100) < 50;
    case LedState::NoId: {
      const uint32_t p = t_ms % 2000;
      return p < 600 && (p % 200) < 80;
    }
    case LedState::Unsynced:
      return (t_ms % 1000) < 500;
    case LedState::Streaming:
      return (t_ms % 1000) < 50;
    case LedState::LowBattery: {
      const uint32_t p = t_ms % 1000;
      return p < 80 || (p >= 200 && p < 280);
    }
    case LedState::Calibrating:
      return (t_ms % 250) < 125;
  }
  return false;
}

}  // namespace node

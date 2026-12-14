// storage.cpp -- NVS persistence (Preferences, namespace "mocap").
//   id       u8     node id (0..14, 0xFF = not provisioned)
//   chan     u8     ESP-NOW channel (1..13)
//   battdiv  float  battery divider ratio V_batt / V_pin
//   cal      blob   node::CalData (versioned, CRC protected)
#include <Preferences.h>

#include "app.h"

Settings g_settings = {mocap::NODE_ID_INVALID, MOCAP_DEFAULT_CHANNEL, MOCAP_BATT_DIVIDER};

static Preferences s_prefs;
static const char* kNs = "mocap";

void storage_begin() {
  if (!s_prefs.begin(kNs, false)) {
    Serial.println("NVS: open failed");
    return;
  }
  g_settings.node_id = s_prefs.getUChar("id", mocap::NODE_ID_INVALID);
  if (g_settings.node_id >= mocap::N_SEG) g_settings.node_id = mocap::NODE_ID_INVALID;
  g_settings.channel = s_prefs.getUChar("chan", MOCAP_DEFAULT_CHANNEL);
  if (g_settings.channel < 1 || g_settings.channel > 13) g_settings.channel = MOCAP_DEFAULT_CHANNEL;
  g_settings.batt_div = s_prefs.getFloat("battdiv", MOCAP_BATT_DIVIDER);
  if (!(g_settings.batt_div > 0.5f && g_settings.batt_div < 10.f)) g_settings.batt_div = MOCAP_BATT_DIVIDER;
}

bool storage_load_cal(node::CalData* cal) {
  if (s_prefs.getBytesLength("cal") != sizeof(node::CalData)) return false;
  if (s_prefs.getBytes("cal", cal, sizeof(node::CalData)) != sizeof(node::CalData)) return false;
  return cal->valid();
}

bool storage_save_cal(const node::CalData& cal) {
  return s_prefs.putBytes("cal", &cal, sizeof cal) == sizeof cal;
}

bool storage_save_settings() {
  bool ok = s_prefs.putUChar("id", g_settings.node_id) == 1;
  ok &= s_prefs.putUChar("chan", g_settings.channel) == 1;
  ok &= s_prefs.putFloat("battdiv", g_settings.batt_div) == sizeof(float);
  return ok;
}

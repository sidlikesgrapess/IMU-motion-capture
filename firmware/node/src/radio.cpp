// radio.cpp -- ESP-NOW: BEACON reception and TDMA NODE_FRAME transmission (SPEC 5.1, 5.2).
#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_timer.h>
#include <esp_wifi.h>

#include "app.h"
#include "mocap_frames.h"
#include "node_config.h"

RadioStats g_radio = {};

static const uint8_t kBroadcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static esp_timer_handle_t s_tdma_timer = nullptr;
static uint16_t s_last_sent_seq = 0;
static bool s_sent_any = false;

// WiFi task context. Keep it short: parse, timestamp, queue.
static void on_recv(const esp_now_recv_info_t* info, const uint8_t* data, int len) {
  const int64_t t_rx = esp_timer_get_time();
  if (len != static_cast<int>(sizeof(mocap::Beacon)) || data[0] != mocap::TYPE_BEACON) return;  // ignore other nodes
  mocap::Beacon b;
  if (!mocap::parse_beacon(data, static_cast<size_t>(len), &b)) {
    g_radio.beacons_bad++;
    return;
  }
  BeaconRx r;
  r.t_rx_local = t_rx;
  r.t_remote = static_cast<int64_t>(mocap::beacon_time64(b));
  r.rx_ts_delta = (info && info->rx_ctrl) ? static_cast<int32_t>(static_cast<uint32_t>(t_rx) - info->rx_ctrl->timestamp) : 0;
  g_beacons.push(r);
  g_radio.beacons_rx++;
}

bool radio_begin(uint8_t channel) {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, true);
  esp_wifi_set_ps(WIFI_PS_NONE);  // no modem sleep: beacons and slots must not be delayed
  if (esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE) != ESP_OK) return false;
  if (esp_now_init() != ESP_OK) return false;
  esp_now_register_recv_cb(on_recv);

  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, kBroadcast, 6);
  peer.channel = 0;  // current channel
  peer.ifidx = WIFI_IF_STA;
  peer.encrypt = false;
  if (esp_now_add_peer(&peer) != ESP_OK) return false;

  // PHY rate: default ESP-NOW rate is 1 Mbps (11b). IDF 5.x API: per-peer rate config.
  esp_now_rate_config_t rc = {};
  rc.phymode = WIFI_PHY_MODE_11G;
  rc.rate = WIFI_PHY_RATE_6M;  // 6 Mbps OFDM: 114 B frame ~ 236 us on air (see docs/firmware.md)
  rc.ersu = false;
  rc.dcm = false;
  esp_err_t e = esp_now_set_peer_rate_config(kBroadcast, &rc);
  g_radio.rate_api_ok = (e == ESP_OK);
  if (e != ESP_OK) {
    g_radio.rate_cfg_err++;
    // Fallback: deprecated interface-wide API (still present in IDF 5.5).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    e = esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);
#pragma GCC diagnostic pop
    Serial.printf("esp_now_set_peer_rate_config failed, fallback esp_wifi_config_espnow_rate -> %d\n", e);
  }
  return true;
}

static void arm(int64_t delay_us) {
  if (delay_us < 50) delay_us = 50;
  esp_timer_start_once(s_tdma_timer, static_cast<uint64_t>(delay_us));
}

// esp_timer task context (high priority). Fires at this node's slot start + guard.
static void tdma_cb(void*) {
  const int64_t now = esp_timer_get_time();
  const uint8_t id = g_node_id.load();
  node::TimeSyncModel m;
  mocap::SampleRecord recs[mocap::MAX_SAMPLES_PER_FRAME];
  uint16_t seq = 0;
  uint8_t n = 0;
  portENTER_CRITICAL(&g_mux);
  m = g_sync;
  if (m.synced) n = g_ring.collect(recs, mocap::MAX_SAMPLES_PER_FRAME, &seq);
  portEXIT_CRITICAL(&g_mux);

  if (!m.synced || id >= mocap::N_SEG) {  // SPEC 5.2: no TX while unsynced
    arm(10000);
    return;
  }
  const int64_t now_remote = m.toRemote(now);
  // The model may have moved since the timer was armed: only transmit inside our own slot.
  const int64_t slot_phase = (now_remote % mocap::FRAME_US) - (static_cast<int64_t>(id) * mocap::SLOT_US + mocap::GUARD_US);
  const bool in_slot = slot_phase >= -200 && slot_phase <= 600;
  if (!in_slot) g_radio.tx_skipped_slot++;
  if (in_slot && n > 0 && (!s_sent_any || seq != s_last_sent_seq)) {
    const uint16_t cur = node::grid_seq(now_remote);
    if (static_cast<uint16_t>(cur - seq) <= node::TX_MAX_STALENESS) {
      uint8_t frame[mocap::NODE_FRAME_MAX];
      const size_t len = mocap::build_node_frame(frame, sizeof frame, id, seq, g_batt_code.load(), g_temp_c.load(),
                                                 g_status_bits.load(), recs, n);
      if (len && esp_now_send(kBroadcast, frame, len) == ESP_OK) {
        g_radio.tx_ok++;
        s_last_sent_seq = seq;
        s_sent_any = true;
      } else {
        g_radio.tx_err++;
      }
    } else {
      g_radio.tx_skipped_stale++;
    }
  }
  // Next slot of this node, in local time.
  const int64_t next_remote = node::tdma_next_tx(now_remote + 1000, id);  // +1 ms: never re-hit this slot
  const int64_t next_local = m.toLocal(next_remote);
  arm(next_local - esp_timer_get_time());
}

// ---- optional sync pulse (bring-up aid, M3 skew measurement) ----------------------------------
// With -DMOCAP_SYNC_PULSE_PIN=<gpio> the node raises that pin for ~1 ms at every full second of
// synced receiver time. Scope two nodes: the edge offset is the inter-node skew (plus esp_timer
// dispatch jitter, typically tens of us).
#ifdef MOCAP_SYNC_PULSE_PIN
static esp_timer_handle_t s_pulse_timer = nullptr;
static bool s_pulse_high = false;
static void pulse_cb(void*) {
  if (s_pulse_high) {
    digitalWrite(MOCAP_SYNC_PULSE_PIN, LOW);
    s_pulse_high = false;
  }
  node::TimeSyncModel m;
  portENTER_CRITICAL(&g_mux);
  m = g_sync;
  portEXIT_CRITICAL(&g_mux);
  const int64_t now = esp_timer_get_time();
  if (!m.synced) {
    esp_timer_start_once(s_pulse_timer, 100000);
    return;
  }
  const int64_t r = m.toRemote(now);
  const int64_t phase = r % 1000000;
  if (phase < 300) {  // we are at the edge: raise now, lower in 1 ms
    digitalWrite(MOCAP_SYNC_PULSE_PIN, HIGH);
    s_pulse_high = true;
    esp_timer_start_once(s_pulse_timer, 1000);
    return;
  }
  const int64_t next = r - phase + 1000000;
  int64_t d = m.toLocal(next) - esp_timer_get_time();
  esp_timer_start_once(s_pulse_timer, static_cast<uint64_t>(d > 50 ? d : 50));
}
#endif

void radio_start_tdma() {
#ifdef MOCAP_SYNC_PULSE_PIN
  pinMode(MOCAP_SYNC_PULSE_PIN, OUTPUT);
  digitalWrite(MOCAP_SYNC_PULSE_PIN, LOW);
  esp_timer_create_args_t pa = {};
  pa.callback = pulse_cb;
  pa.dispatch_method = ESP_TIMER_TASK;
  pa.name = "syncpulse";
  esp_timer_create(&pa, &s_pulse_timer);
  esp_timer_start_once(s_pulse_timer, 100000);
#endif
  esp_timer_create_args_t args = {};
  args.callback = tdma_cb;
  args.arg = nullptr;
  args.dispatch_method = ESP_TIMER_TASK;
  args.name = "tdma";
  args.skip_unhandled_events = false;
  esp_timer_create(&args, &s_tdma_timer);
  arm(10000);
}

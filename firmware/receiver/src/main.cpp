// IMU mocap suit -- receiver (SPEC 7).
//
//   WiFi task (core 0)       ESP-NOW RX callback: length/type check, timestamp, copy into a
//                            lock-free SPSC ring, notify. Never touches the UART.
//   esp_timer task (core 0)  BEACON every 100 ms in TDMA slot 15, t_us captured right before
//                            esp_now_send().
//   proc task (core 1)       CRC check + de-dup + stats, COBS SAMPLE frames, TIME every 50 ms,
//                            STATUS at 1 Hz, all UART0 writes (921600 8N1). Drops (and counts)
//                            frames instead of blocking when the UART TX buffer is full.
#include <Arduino.h>
#include <WiFi.h>
#include <driver/uart.h>
#include <esp_now.h>
#include <esp_timer.h>
#include <esp_wifi.h>

#include <string.h>

#include "cobs.h"
#include "crc16.h"
#include "mocap_frames.h"
#include "mocap_proto.h"
#include "rx_dedup.h"
#include "spsc_ring.h"

#ifndef MOCAP_DEFAULT_CHANNEL
#define MOCAP_DEFAULT_CHANNEL 1
#endif

namespace {

constexpr int PIN_LED = 2;
constexpr size_t UART_TX_BUFFER = 16384;
constexpr int64_t BEACON_PHASE_US = mocap::BEACON_SLOT * mocap::SLOT_US + mocap::GUARD_US;  // 18 850 us

struct RxFrame {
  int64_t t_rx;
  int8_t rssi;
  uint8_t len;
  uint8_t data[mocap::NODE_FRAME_MAX];
};

const uint8_t kBroadcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

mocap::SpscRing<RxFrame, 64> s_rxq;  // 64 x 128 B; ~ 40 ms of traffic at full load
TaskHandle_t s_proc_task = nullptr;
esp_timer_handle_t s_beacon_timer = nullptr;
int64_t s_next_beacon = 0;
uint16_t s_beacon_seq = 0;
rx::Dedup s_dedup;

// counters (diagnostic; single writer each)
volatile uint32_t s_rx_frames = 0, s_rx_ignored = 0, s_rxq_drops = 0;
uint32_t s_uart_drops = 0, s_beacon_tx_err = 0;

// ---- radio callbacks (WiFi task) ----------------------------------------------------------------
void on_recv(const esp_now_recv_info_t* info, const uint8_t* data, int len) {
  const int64_t t = esp_timer_get_time();
  if (len < static_cast<int>(mocap::node_frame_size(1)) || len > static_cast<int>(mocap::NODE_FRAME_MAX) ||
      data[0] != mocap::TYPE_NODE_FRAME) {
    s_rx_ignored = s_rx_ignored + 1;
    return;
  }
  RxFrame* f = s_rxq.reserve();
  if (!f) {
    s_rxq_drops = s_rxq_drops + 1;
    return;
  }
  f->t_rx = t;
  f->rssi = (info && info->rx_ctrl) ? static_cast<int8_t>(info->rx_ctrl->rssi) : 0;
  f->len = static_cast<uint8_t>(len);
  memcpy(f->data, data, static_cast<size_t>(len));
  s_rxq.commit();
  s_rx_frames = s_rx_frames + 1;
  if (s_proc_task) xTaskNotifyGive(s_proc_task);
}

// ---- beacon (esp_timer task) --------------------------------------------------------------------
void arm_beacon() {
  const int64_t now = esp_timer_get_time();
  while (s_next_beacon <= now + 200) s_next_beacon += mocap::BEACON_PERIOD_US;
  esp_timer_start_once(s_beacon_timer, static_cast<uint64_t>(s_next_beacon - now));
}

void beacon_cb(void*) {
  uint8_t buf[sizeof(mocap::Beacon)];
  const int64_t t = esp_timer_get_time();  // as close to TX as we can get from user code
  const size_t len = mocap::build_beacon(buf, sizeof buf, s_beacon_seq++, static_cast<uint64_t>(t));
  if (esp_now_send(kBroadcast, buf, len) != ESP_OK) s_beacon_tx_err++;
  s_next_beacon += mocap::BEACON_PERIOD_US;
  arm_beacon();
}

// ---- UART ---------------------------------------------------------------------------------------
// Writes a whole COBS frame or nothing (never blocks on a full TX buffer).
bool uart_send_frame(const uint8_t* decoded, size_t len, bool stamp_time_now = false) {
  uint8_t enc[mocap::cobs_max_encoded(mocap::HOST_FRAME_MAX) + 1];
  uint8_t tmp[mocap::HOST_FRAME_MAX];
  const uint8_t* src = decoded;
  if (stamp_time_now) {
    // TIME: t_us = receiver time at the moment the frame is handed to the UART driver.
    memcpy(tmp, decoded, len);
    const uint32_t t = static_cast<uint32_t>(esp_timer_get_time());
    memcpy(tmp + offsetof(mocap::HostTime, t_us), &t, sizeof t);
    mocap::crc16_append(tmp, len - 2);
    src = tmp;
  }
  const size_t n = mocap::cobs_encode_frame(src, len, enc, sizeof enc);
  if (!n) return false;
  size_t free_bytes = 0;
  if (uart_get_tx_buffer_free_size(UART_NUM_0, &free_bytes) != ESP_OK || free_bytes < n) {
    s_uart_drops++;
    return false;
  }
  Serial.write(enc, n);
  return true;
}

void forward_sample(void*, const mocap::NodeFrameHeader& hdr, uint16_t seq, const mocap::SampleRecord& s, int8_t rssi) {
  uint8_t buf[sizeof(mocap::HostSample)];
  const size_t len = mocap::build_host_sample(buf, sizeof buf, hdr, seq, s, rssi);
  if (len) uart_send_frame(buf, len);
}

// ---- processing task (core 1) -------------------------------------------------------------------
void proc_task(void*) {
  int64_t next_time = esp_timer_get_time() + mocap::TIME_PERIOD_US;
  int64_t next_status = esp_timer_get_time() + mocap::STATUS_PERIOD_US;
  uint16_t time_seq = 0;
  int64_t last_activity = 0;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, 1);  // woken by RX; 1 tick (1 ms) timeout for the periodic frames

    while (const RxFrame* f = s_rxq.peek()) {
      if (s_dedup.onFrame(f->data, f->len, f->rssi, f->t_rx, forward_sample, nullptr) >= 0) last_activity = f->t_rx;
      s_rxq.release();
    }

    const int64_t now = esp_timer_get_time();
    if (now >= next_time) {
      uint8_t buf[sizeof(mocap::HostTime)];
      const size_t len = mocap::build_host_time(buf, sizeof buf, time_seq++, 0);
      uart_send_frame(buf, len, true);
      next_time += mocap::TIME_PERIOD_US;
      if (next_time < now) next_time = now + mocap::TIME_PERIOD_US;  // fell behind: don't burst
    }
    if (now >= next_status) {
      mocap::HostStatusEntry e[mocap::TDMA_SLOTS];
      const uint8_t n = s_dedup.snapshot(now, e, mocap::TDMA_SLOTS);
      uint8_t buf[mocap::HOST_STATUS_MAX];
      const size_t len = mocap::build_host_status(buf, sizeof buf, static_cast<uint32_t>(now), e, n);
      if (len) uart_send_frame(buf, len);
      next_status += mocap::STATUS_PERIOD_US;
      if (next_status < now) next_status = now + mocap::STATUS_PERIOD_US;
    }

    // LED: solid while frames arrive, 1 Hz blink when no node is heard.
    const bool active = (now - last_activity) < 1000000;
    digitalWrite(PIN_LED, active ? HIGH : (((now / 500000) & 1) ? HIGH : LOW));
  }
}

bool radio_begin(uint8_t channel) {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, true);
  esp_wifi_set_ps(WIFI_PS_NONE);
  if (esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE) != ESP_OK) return false;
  if (esp_now_init() != ESP_OK) return false;
  esp_now_register_recv_cb(on_recv);
  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, kBroadcast, 6);
  peer.channel = 0;
  peer.ifidx = WIFI_IF_STA;
  peer.encrypt = false;
  if (esp_now_add_peer(&peer) != ESP_OK) return false;
  esp_now_rate_config_t rc = {};
  rc.phymode = WIFI_PHY_MODE_11G;
  rc.rate = WIFI_PHY_RATE_6M;
  rc.ersu = false;
  rc.dcm = false;
  if (esp_now_set_peer_rate_config(kBroadcast, &rc) != ESP_OK) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);
#pragma GCC diagnostic pop
  }
  return true;
}

}  // namespace

void setup() {
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_LED, HIGH);
  Serial.setTxBufferSize(UART_TX_BUFFER);  // must precede begin()
  Serial.begin(mocap::UART_BAUD);
  s_dedup.reset();

  xTaskCreatePinnedToCore(proc_task, "proc", 6144, nullptr, 15, &s_proc_task, 1);

  if (!radio_begin(MOCAP_DEFAULT_CHANNEL)) {
    // No text on UART0 (binary link). Signal with a fast LED blink forever.
    for (;;) {
      digitalWrite(PIN_LED, !digitalRead(PIN_LED));
      delay(50);
    }
  }

  esp_timer_create_args_t args = {};
  args.callback = beacon_cb;
  args.dispatch_method = ESP_TIMER_TASK;
  args.name = "beacon";
  esp_timer_create(&args, &s_beacon_timer);
  // First beacon at the next t with t mod 100 ms == slot 15 + guard.
  const int64_t now = esp_timer_get_time();
  s_next_beacon = now - (now % mocap::BEACON_PERIOD_US) + BEACON_PHASE_US;
  arm_beacon();
}

void loop() { vTaskDelay(pdMS_TO_TICKS(1000)); }

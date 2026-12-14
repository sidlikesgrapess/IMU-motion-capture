// imu.h -- IMU driver abstraction (SPEC 2: keep IImu so the IMU can be swapped later).
#pragma once

#include <stdint.h>

struct ImuRawSample {
  int16_t acc[3];  // raw counts, sensor frame
  int16_t gyr[3];
};

class IImu {
 public:
  enum class FifoStatus : uint8_t { Ok, Overflow, Error };

  virtual ~IImu() = default;
  // Detects and configures the sensor (rates, ranges, filters, FIFO, data-ready INT).
  virtual bool begin() = 0;
  virtual uint8_t whoAmI() const = 0;
  virtual const char* name() const = 0;

  // Drains up to `max` complete samples (oldest first). *n = samples returned,
  // *remaining = complete samples still in the FIFO afterwards. On overflow the FIFO is reset and
  // Overflow returned (*n = 0).
  virtual FifoStatus readFifo(ImuRawSample* out, int max, int* n, int* remaining) = 0;
  virtual bool resetFifo() = 0;
  virtual bool readTemperature(float* temp_c) = 0;
  // Polls the sticky overflow flag (clears it). Returns true if an overflow happened.
  virtual bool checkOverflowFlag() = 0;
};

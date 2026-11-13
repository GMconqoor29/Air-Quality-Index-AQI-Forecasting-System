#pragma once

#include <Arduino.h>

// Sensor protocol shared with the backend. See docs/SENSOR_PROTOCOL.md.
//
// Every physical sensor is wrapped in a SensorDriver. A driver reports one
// SensorSample per report cycle: an overall status, an optional error code,
// and the channels it measures. Adding a sensor means writing one driver and
// registering it in main.cpp; the telemetry builder and backend need no changes
// unless the sensor introduces a new channel name.

// Status vocabulary (serialized as upper-case strings).
enum class SensorStatus : uint8_t {
  VALID,        // all advertised channels carry fresh, in-range values
  WARMING_UP,   // sensor responds but has no first measurement yet
  INVALID,      // sensor responds but the reading failed (CRC, NaN, out of range, stale)
  UNAVAILABLE   // sensor does not respond at all (wiring, power, address)
};

const char *sensorStatusName(SensorStatus status);

constexpr uint8_t MAX_SENSOR_CHANNELS = 6;

struct ChannelReading {
  const char *name = nullptr;  // registered channel name, e.g. "temperatureC"
  float value = NAN;
  bool valid = false;
};

struct SensorSample {
  SensorStatus status = SensorStatus::UNAVAILABLE;
  const char *error = nullptr;  // machine-readable reason, e.g. "NO_I2C_ACK"; null when VALID
  ChannelReading channels[MAX_SENSOR_CHANNELS];
  uint8_t channelCount = 0;

  // Declare a channel. Invalid channels are still declared so the backend knows
  // what the sensor is supposed to measure; they serialize as null.
  void addChannel(const char *name, float value, bool valid);

  // Mark every declared channel invalid and set the failure status.
  void fail(SensorStatus failureStatus, const char *errorCode);
};

class SensorDriver {
public:
  virtual ~SensorDriver() = default;

  // Stable lower-case identifier used as the JSON key, e.g. "dht22".
  virtual const char *id() const = 0;

  virtual void begin() = 0;

  virtual SensorSample read() = 0;
};

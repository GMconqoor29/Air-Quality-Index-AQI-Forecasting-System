#pragma once

#include <Arduino.h>
#include <DHT.h>

#include "sensors/sensor_driver.h"

// DHT22 / AM2302 single-wire temperature and humidity sensor.
// Channels: temperatureC, humidityPct.
class Dht22Driver : public SensorDriver {
public:
  Dht22Driver(uint8_t pin, uint8_t type);

  const char *id() const override { return "dht22"; }
  void begin() override;
  SensorSample read() override;

private:
  DHT dht;
  uint8_t pin;
  unsigned long beganAtMs = 0;
};

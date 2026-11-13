#pragma once

#include <Arduino.h>

#include "sensors/scd40.h"
#include "sensors/sensor_driver.h"

// Sensirion SCD40 photoacoustic CO2 sensor on I2C.
// Channels: co2Ppm, temperatureC, humidityPct.
class Scd40Driver : public SensorDriver {
public:
  Scd40Driver(uint8_t address, int sdaPin, int sclPin, bool lowPowerMode);

  const char *id() const override { return "scd40"; }
  void begin() override;
  SensorSample read() override;

private:
  Scd40 scd40;
  uint8_t address;
  int sdaPin;
  int sclPin;
  bool lowPowerMode;

  bool hasMeasurement = false;
  Scd40Reading lastReading{};
  unsigned long lastMeasurementMs = 0;
  unsigned long beganAtMs = 0;

  unsigned long measurementIntervalMs() const;
};

#include "sensors/scd40_driver.h"

#include <Wire.h>

#include "system/logger.h"

namespace {
// The SCD40 measures every 5 s (standard) or every 30 s (low power).
constexpr unsigned long STANDARD_INTERVAL_MS = 5000;
constexpr unsigned long LOW_POWER_INTERVAL_MS = 30000;

bool inRange(float value, float low, float high) {
  return !isnan(value) && value >= low && value <= high;
}
}  // namespace

Scd40Driver::Scd40Driver(uint8_t i2cAddress, int sda, int scl, bool lowPower)
    : scd40(i2cAddress), address(i2cAddress), sdaPin(sda), sclPin(scl), lowPowerMode(lowPower) {}

unsigned long Scd40Driver::measurementIntervalMs() const {
  return lowPowerMode ? LOW_POWER_INTERVAL_MS : STANDARD_INTERVAL_MS;
}

void Scd40Driver::begin() {
  Wire.begin(sdaPin, sclPin);
  beganAtMs = millis();
  if (scd40.begin(lowPowerMode)) {
    logPrintf("[OK] Tim thay SCD40 (0x%02X), che do %s.\n", address,
              lowPowerMode ? "low-power 30s" : "standard 5s");
  } else {
    logPrintf("[WARN] Khong tim thay SCD40 tai 0x%02X! Kiem tra SDA(%d), SCL(%d)\n", address,
              sdaPin, sclPin);
  }
}

SensorSample Scd40Driver::read() {
  SensorSample sample;

  if (!scd40.isConnected() && !scd40.begin(lowPowerMode)) {
    sample.addChannel("co2Ppm", NAN, false);
    sample.addChannel("temperatureC", NAN, false);
    sample.addChannel("humidityPct", NAN, false);
    sample.fail(SensorStatus::UNAVAILABLE, "NO_I2C_ACK");
    hasMeasurement = false;
    beganAtMs = millis();
    return sample;
  }

  const char *readError = nullptr;
  if (scd40.isDataReady()) {
    Scd40Reading reading{};
    if (scd40.readMeasurement(reading)) {
      lastReading = reading;
      lastMeasurementMs = millis();
      hasMeasurement = true;
    } else {
      readError = "CRC_ERROR";
    }
  }

  sample.addChannel("co2Ppm", static_cast<float>(lastReading.co2Ppm), hasMeasurement);
  sample.addChannel("temperatureC", lastReading.temperatureC, hasMeasurement);
  sample.addChannel("humidityPct", lastReading.humidityPct, hasMeasurement);

  if (readError != nullptr) {
    sample.fail(SensorStatus::INVALID, readError);
    logPrintf("[SCD40] Loi doc du lieu I2C / CRC!\n");
    return sample;
  }

  if (!hasMeasurement) {
    // First measurement arrives one interval after start; allow some margin.
    const unsigned long warmupMs = measurementIntervalMs() * 2;
    if (millis() - beganAtMs < warmupMs) {
      sample.fail(SensorStatus::WARMING_UP, "FIRST_MEASUREMENT");
    } else {
      sample.fail(SensorStatus::INVALID, "NO_DATA");
    }
    return sample;
  }

  // Data-ready is not set between measurements; reuse the cached sample while fresh.
  if (millis() - lastMeasurementMs > measurementIntervalMs() * 3) {
    sample.fail(SensorStatus::INVALID, "STALE_DATA");
    return sample;
  }

  if (lastReading.co2Ppm == 0 || lastReading.co2Ppm > 40000 ||
      !inRange(lastReading.temperatureC, -10.0f, 60.0f) ||
      !inRange(lastReading.humidityPct, 0.0f, 100.0f)) {
    sample.fail(SensorStatus::INVALID, "OUT_OF_RANGE");
    return sample;
  }

  sample.status = SensorStatus::VALID;
  logPrintf("[SCD40] CO2: %u ppm | Temp: %.1f C | Hum: %.1f %%\n",
            static_cast<unsigned>(lastReading.co2Ppm), lastReading.temperatureC,
            lastReading.humidityPct);
  return sample;
}

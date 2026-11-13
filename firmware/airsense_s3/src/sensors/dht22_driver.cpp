#include "sensors/dht22_driver.h"

#include "system/logger.h"

namespace {
// DHT22 needs about 2 s after power-up before the first valid conversion.
constexpr unsigned long DHT22_WARMUP_MS = 2000;

bool inRange(float value, float low, float high) {
  return !isnan(value) && value >= low && value <= high;
}
}  // namespace

Dht22Driver::Dht22Driver(uint8_t dataPin, uint8_t type) : dht(dataPin, type), pin(dataPin) {}

void Dht22Driver::begin() {
  dht.begin();
  beganAtMs = millis();
}

SensorSample Dht22Driver::read() {
  SensorSample sample;
  const float temperatureC = dht.readTemperature();
  const float humidityPct = dht.readHumidity();
  sample.addChannel("temperatureC", temperatureC, true);
  sample.addChannel("humidityPct", humidityPct, true);

  if (isnan(temperatureC) || isnan(humidityPct)) {
    if (millis() - beganAtMs < DHT22_WARMUP_MS) {
      sample.fail(SensorStatus::WARMING_UP, "FIRST_MEASUREMENT");
    } else {
      // The single-wire protocol cannot tell a missing sensor from a failed read.
      sample.fail(SensorStatus::INVALID, "NO_RESPONSE");
      logPrintf("[DHT22] Khong doc duoc du lieu (kiem tra GPIO %d)\n", pin);
    }
    return sample;
  }

  if (!inRange(temperatureC, -40.0f, 80.0f) || !inRange(humidityPct, 0.0f, 100.0f)) {
    sample.fail(SensorStatus::INVALID, "OUT_OF_RANGE");
    logPrintf("[DHT22] Gia tri ngoai dai do: %.1f C, %.1f %%\n", temperatureC, humidityPct);
    return sample;
  }

  sample.status = SensorStatus::VALID;
  logPrintf("[DHT22] Temp: %.1f C | Hum: %.1f %%\n", temperatureC, humidityPct);
  return sample;
}

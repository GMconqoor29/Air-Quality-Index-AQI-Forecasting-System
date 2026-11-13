# AirSense Extensible Sensor Protocol (Schema v2)

## Architecture Overview

To add a new sensor (e.g., `PMS7003`, `BME280`) without rewriting telemetry builders, database schemas, or React UI cards, AirSense enforces a 3-layer contract:

1. **Firmware Driver Interface (`SensorDriver`)** — [`firmware/airsense_s3/include/sensors/sensor_driver.h`](../firmware/airsense_s3/include/sensors/sensor_driver.h)
2. **Self-Describing MQTT/HTTP Telemetry JSON (`schemaVersion: 2`)** — [`firmware/airsense_s3/src/telemetry/telemetry_builder.cpp`](../firmware/airsense_s3/src/telemetry/telemetry_builder.cpp)
3. **Backend Channel Registry & Dynamic UI** — [`src/serving/ingestor.py`](../src/serving/ingestor.py) & [`frontend/src/components/DeviceStatus/DeviceStatus.jsx`](../frontend/src/components/DeviceStatus/DeviceStatus.jsx)

---

## 1. JSON Telemetry Schema v2

```json
{
  "schemaVersion": 2,
  "deviceId": "AIRSENSE-001",
  "messageId": "AIRSENSE-001:b7f3a901:100000",
  "bootId": "b7f3a901",
  "sequence": 100000,
  "measuredAt": "2025-11-08T06:30:00Z",
  "uptimeMs": 45200,
  "timeQuality": "SYNCED",
  "reportIntervalSec": 30,
  "diagnostics": {
    "resetReason": "POWER_ON",
    "brownoutCount": 0
  },
  "sensors": {
    "dht22": {
      "status": "INVALID",
      "error": "NO_RESPONSE",
      "channels": {
        "temperatureC": null,
        "humidityPct": null
      }
    },
    "scd40": {
      "status": "VALID",
      "error": null,
      "channels": {
        "co2Ppm": 815,
        "temperatureC": 27.5,
        "humidityPct": 61.0
      }
    }
  }
}
```

### Status Vocabulary (`SensorStatus`)

| Status | Meaning | Dashboard Display |
| :--- | :--- | :--- |
| `VALID` | Fresh, in-range measurement on all declared channels | Teal/green chip + fused into `sensor_telemetry` |
| `WARMING_UP` | Sensor powered on, waiting for first cycle (`FIRST_MEASUREMENT`) | Amber chip, excluded from telemetry values |
| `INVALID` | Sensor responds but reading failed (`NO_RESPONSE`, `CRC_ERROR`, `OUT_OF_RANGE`, `STALE_DATA`, `NO_DATA`) | Red chip + top fault banner + `SEN-404` alert |
| `UNAVAILABLE` | Bus/device unreachable (`NO_I2C_ACK`) | Red chip + top fault banner + `SEN-404` alert |

---

## 2. Registered Channel Names (`SENSOR_CHANNEL_REGISTRY`)

Defined in [`src/serving/ingestor.py`](../src/serving/ingestor.py):

| Firmware Channel Key | Canonical SQLite Column | Unit |
| :--- | :--- | :--- |
| `temperatureC` | `temperature` | °C |
| `humidityPct` | `relative_humidity` | % |
| `co2Ppm` | `co2_ppm` | ppm |
| `pm25UgM3` | `dust_estimate` (fused as `pm25`) | µg/m³ |
| `dustEstimateUgM3` | `dust_estimate` (fused as `pm25`) | µg/m³ |
| `pm10UgM3` | `pm10` | µg/m³ |
| `pressureHpa` | `pressure` | hPa |

When multiple `VALID` sensors advertise the same channel (e.g., both `dht22` and `scd40` report `temperatureC`), the backend takes the **first valid sensor** in registration order (`dht22` primary → `scd40` automatic fallback).

---

## 3. How to Add a New Sensor (e.g., `PMS7003`)

1. Create `include/sensors/pms7003_driver.h` & `src/sensors/pms7003_driver.cpp` inheriting `SensorDriver`:
   - `id()` returns `"pms7003"`.
   - `begin()` initializes UART/Serial.
   - `read()` fills `SensorSample` via `sample.addChannel("pm25UgM3", pm25, true)` and `sample.addChannel("pm10UgM3", pm10, true)` (or `sample.fail(SensorStatus::UNAVAILABLE, "NO_RESPONSE")`).
2. Register `&pms7003Driver` in `SensorDriver *const sensors[]` inside `firmware/airsense_s3/src/main.cpp`.
3. No changes are needed in `TelemetryBuilder`, `ingestor.py`, or `DeviceStatus.jsx` — PM2.5/PM10 values automatically store in `sensor_telemetry`, fuse into `get_fused_readings()`, and trigger fault notifications if the sensor fails.

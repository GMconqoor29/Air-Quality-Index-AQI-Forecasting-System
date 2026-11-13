#pragma once

#include <Arduino.h>

#include "sensors/sensor_driver.h"
#include "sensors/sensor_types.h"
#include "system/power_manager.h"

// One driver's result for the current report cycle.
struct SensorReport {
  const char *sensorId = nullptr;
  SensorSample sample;
};

// Builds AirSense telemetry schemaVersion 2 (see docs/SENSOR_PROTOCOL.md):
// a per-sensor "sensors" map instead of fixed value fields, plus device
// diagnostics such as the last reset reason and brownout count.
class TelemetryBuilder {
public:
    TelemetryBuilder(const char* deviceId);

    void begin();

    String buildJson(
        const SensorReport* reports,
        size_t reportCount,
        uint32_t uptimeMs,
        uint32_t reportIntervalSec,
        const ResetDiagnostics& diagnostics
    );

    // Backward-compatible schemaVersion 1 builder for legacy callers/contract checks.
    String buildJson(
        const EnvironmentReading& reading,
        uint32_t uptimeMs,
        uint32_t reportIntervalSec
    );

private:
    String deviceId;
    String bootId;
    uint64_t sequence;

    String generateBootId();
    String getIsoTimestamp(bool& synced);
};

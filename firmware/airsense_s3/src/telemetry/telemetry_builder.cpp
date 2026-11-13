#include "telemetry/telemetry_builder.h"
#include "config.h"
#include <ArduinoJson.h>
#include <Preferences.h>
#include <cstring>
#include <time.h>

namespace {
void fillIdentityAndTime(
    JsonDocument& doc,
    const String& deviceId,
    const String& bootId,
    uint64_t& sequence,
    int schemaVersion,
    const String& timestamp,
    bool timeSynced,
    uint32_t uptimeMs,
    uint32_t reportIntervalSec
) {
    doc["schemaVersion"] = schemaVersion;
    doc["deviceId"] = deviceId;

    String messageId = deviceId + ":" +
                       bootId + ":" +
                       String(sequence);

    doc["messageId"] = messageId;
    doc["bootId"] = bootId;
    doc["sequence"] = sequence++;

    if (timeSynced) {
        doc["measuredAt"] = timestamp;
    } else {
        doc["measuredAt"] = nullptr;
    }

    doc["uptimeMs"] = uptimeMs;
    doc["timeQuality"] = timeSynced ? "SYNCED" : "UNSYNCED";
    doc["reportIntervalSec"] = reportIntervalSec;
}
}  // namespace

TelemetryBuilder::TelemetryBuilder(const char* id)
    : deviceId(id), sequence(0) {}

void TelemetryBuilder::begin() {
    bootId = generateBootId();

    // Lưu và tăng bộ đếm khởi động trong Flash NVS để sequence không bao giờ bị trùng (ID_CONFLICT)
    // giữa các lần nhấn nút Reset trên ESP32 khi dùng chung bootId đã provision.
    Preferences prefs;
    prefs.begin("airsense_seq", false);
    uint32_t bootCount = prefs.getUInt("boot_count", 0) + 1;
    prefs.putUInt("boot_count", bootCount);
    prefs.end();

    sequence = static_cast<uint64_t>(bootCount) * 100000ULL;
}

String TelemetryBuilder::generateBootId() {
    // Sử dụng bootId khớp với bản ghi đã provision trong backend/provision/simulator.sql ("b7f3a901")
    return String(DEFAULT_BOOT_ID);
}

String TelemetryBuilder::getIsoTimestamp(bool& synced) {
    time_t now = time(nullptr);

    // Basic clock synchronization check.
    synced = now >= 1760000000;

    if (!synced) {
        return "";
    }

    struct tm utcTime;
    gmtime_r(&now, &utcTime);

    char buffer[25];

    strftime(buffer, sizeof(buffer),
             "%Y-%m-%dT%H:%M:%SZ", &utcTime);

    return String(buffer);
}

String TelemetryBuilder::buildJson(
    const SensorReport* reports,
    size_t reportCount,
    uint32_t uptimeMs,
    uint32_t reportIntervalSec,
    const ResetDiagnostics& diagnostics
) {
    JsonDocument doc;

    bool timeSynced = false;
    String timestamp = getIsoTimestamp(timeSynced);

    fillIdentityAndTime(
        doc, deviceId, bootId, sequence, 2,
        timestamp, timeSynced, uptimeMs, reportIntervalSec
    );

    // Power / reset diagnostics
    JsonObject diag = doc["diagnostics"].to<JsonObject>();
    diag["resetReason"] = diagnostics.resetReason ? diagnostics.resetReason : "UNKNOWN";
    diag["brownoutCount"] = diagnostics.brownoutCount;

    // Extensible per-sensor protocol map + first-valid canonical summaries
    JsonObject sensors = doc["sensors"].to<JsonObject>();
    JsonObject quality = doc["quality"].to<JsonObject>();
    JsonObject errors = doc["errors"].to<JsonObject>();

    bool hasTemp = false;
    bool hasHum = false;
    bool hasCo2 = false;
    bool hasDust = false;
    float tempVal = 0.0f;
    float humVal = 0.0f;
    float co2Val = 0.0f;
    float dustVal = 0.0f;

    for (size_t i = 0; i < reportCount; i++) {
        const SensorReport& report = reports[i];
        if (!report.sensorId) {
            continue;
        }
        const char* statusStr = sensorStatusName(report.sample.status);
        quality[report.sensorId] = statusStr;
        if (report.sample.error != nullptr) {
            errors[report.sensorId] = report.sample.error;
        }

        JsonObject sensorObj = sensors[report.sensorId].to<JsonObject>();
        sensorObj["status"] = statusStr;
        if (report.sample.error != nullptr) {
            sensorObj["error"] = report.sample.error;
        } else {
            sensorObj["error"] = nullptr;
        }

        JsonObject channels = sensorObj["channels"].to<JsonObject>();
        for (uint8_t c = 0; c < report.sample.channelCount; c++) {
            const ChannelReading& ch = report.sample.channels[c];
            if (!ch.name) {
                continue;
            }
            if (ch.valid && !isnan(ch.value)) {
                channels[ch.name] = ch.value;

                if (report.sample.status == SensorStatus::VALID) {
                    if (std::strcmp(ch.name, "temperatureC") == 0 && !hasTemp) {
                        tempVal = ch.value;
                        hasTemp = true;
                    } else if (std::strcmp(ch.name, "humidityPct") == 0 && !hasHum) {
                        humVal = ch.value;
                        hasHum = true;
                    } else if (std::strcmp(ch.name, "co2Ppm") == 0 && !hasCo2) {
                        co2Val = ch.value;
                        hasCo2 = true;
                    } else if ((std::strcmp(ch.name, "pm25UgM3") == 0 ||
                                std::strcmp(ch.name, "dustEstimateUgM3") == 0) &&
                               !hasDust) {
                        dustVal = ch.value;
                        hasDust = true;
                    }
                }
            } else {
                channels[ch.name] = nullptr;
            }
        }
    }

    // Backward-compatible summary fields
    JsonObject values = doc["values"].to<JsonObject>();
    if (hasTemp && hasHum) {
        values["temperatureC"] = tempVal;
        values["humidityPct"] = humVal;
    } else {
        if (hasTemp) {
            values["temperatureC"] = tempVal;
        } else {
            values["temperatureC"] = nullptr;
        }
        if (hasHum) {
            values["humidityPct"] = humVal;
        } else {
            values["humidityPct"] = nullptr;
        }
    }
    if (hasCo2) {
        values["co2Ppm"] = static_cast<int>(co2Val + 0.5f);
    } else {
        values["co2Ppm"] = nullptr;
    }
    values["gasRelative"] = nullptr;
    if (hasDust) {
        values["dustEstimateUgM3"] = dustVal;
    } else {
        values["dustEstimateUgM3"] = nullptr;
    }

    JsonObject raw = doc["raw"].to<JsonObject>();
    raw["gasAdcCounts"] = nullptr;
    raw["gasAdcMv"] = nullptr;
    raw["dustAdcCounts"] = nullptr;
    raw["dustAdcMv"] = nullptr;

    JsonObject calibration = doc["calibration"].to<JsonObject>();
    calibration["gasId"] = nullptr;
    calibration["dustId"] = nullptr;

    String json;
    serializeJson(doc, json);
    return json;
}

String TelemetryBuilder::buildJson(
    const EnvironmentReading& reading,
    uint32_t uptimeMs,
    uint32_t reportIntervalSec
) {
    JsonDocument doc;

    bool timeSynced = false;
    String timestamp = getIsoTimestamp(timeSynced);

    fillIdentityAndTime(
        doc, deviceId, bootId, sequence, 1,
        timestamp, timeSynced, uptimeMs, reportIntervalSec
    );

    // Converted sensor values
    JsonObject values = doc["values"].to<JsonObject>();

    if (reading.temperatureHumidityValid) {
        values["temperatureC"] = reading.temperatureC;
        values["humidityPct"] = reading.humidityPct;
    } else {
        values["temperatureC"] = nullptr;
        values["humidityPct"] = nullptr;
    }

    values["gasRelative"] = nullptr;
    values["dustEstimateUgM3"] = nullptr;

    // Raw ADC evidence (sensors not connected yet)
    JsonObject raw = doc["raw"].to<JsonObject>();

    raw["gasAdcCounts"] = nullptr;
    raw["gasAdcMv"] = nullptr;
    raw["dustAdcCounts"] = nullptr;
    raw["dustAdcMv"] = nullptr;

    // Sensor quality
    JsonObject quality = doc["quality"].to<JsonObject>();

    const bool dhtOk = reading.dht22Valid ||
        (reading.temperatureHumiditySource == EnvironmentSource::DHT22 && reading.temperatureHumidityValid);
    const bool scdOk = reading.scd40Valid || reading.co2Valid ||
        (reading.temperatureHumiditySource == EnvironmentSource::SCD40 && reading.temperatureHumidityValid);

    quality["dht22"] = dhtOk ? "VALID" : "INVALID";
    quality["scd40"] = scdOk ? "VALID" : "UNAVAILABLE";

    // Calibration references
    JsonObject calibration =
        doc["calibration"].to<JsonObject>();

    calibration["gasId"] = nullptr;
    calibration["dustId"] = nullptr;

    String json;
    serializeJson(doc, json);

    return json;
}

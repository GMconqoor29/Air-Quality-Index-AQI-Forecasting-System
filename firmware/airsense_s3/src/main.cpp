/*
 * AirSense ESP32-S3 Firmware
 * Cảm biến: DHT22 + SCD40 (qua giao thức SensorDriver mở rộng được)
 * Chống sụt áp (Brownout): hạ xung CPU, giảm TX Wi-Fi + Modem Sleep, giãn nhịp khởi tạo.
 */

#include <Arduino.h>

#include "config.h"
#include "connectivity/connectivity.h"
#include "sensors/dht22_driver.h"
#include "sensors/scd40_driver.h"
#include "sensors/sensor_driver.h"
#include "system/device_config.h"
#include "system/logger.h"
#include "system/power_manager.h"
#include "system/serial_commands.h"
#include "telemetry/telemetry_builder.h"

// ================= KHỞI TẠO ĐỐI TƯỢNG =================

DeviceConfig deviceConfig = DeviceConfig::load();
Connectivity net(deviceConfig);
SerialCommands commands(deviceConfig, net);

Dht22Driver dht22Driver(DHT_PIN, DHT_TYPE);
Scd40Driver scd40Driver(SCD40_ADDR, I2C_SDA_PIN, I2C_SCL_PIN, SCD40_LOW_POWER_MODE);
SensorDriver *const sensors[] = {
    &dht22Driver,
    &scd40Driver,
};
constexpr size_t SENSOR_COUNT = sizeof(sensors) / sizeof(sensors[0]);

TelemetryBuilder telemetry(DEVICE_ID);
ResetDiagnostics resetDiagnostics;

const String telemetryTopic = String("airsense/") + DEVICE_ID + "/telemetry";
unsigned long lastReport = 0;

// ==================== GỬI TELEMETRY ====================

void publishTelemetry(const String &payload) {
  if (!net.mqttConnected()) {
    logPrintf("[MQTT] Mat ket noi broker; khong the publish tin nhan.\n");
    return;
  }

  if (net.publish(telemetryTopic, payload)) {
    logPrintf("[MQTT] Publish THANH CONG toi topic: %s\n", telemetryTopic.c_str());
  } else {
    logPrintf("[MQTT] Publish THAT BAI!\n");
  }
}

void reportCycle() {
  logPrintf("------------------------------------------\n");

  SensorReport reports[SENSOR_COUNT];
  for (size_t i = 0; i < SENSOR_COUNT; i++) {
    reports[i].sensorId = sensors[i]->id();
    reports[i].sample = sensors[i]->read();
  }

  const String payload = telemetry.buildJson(
      reports, SENSOR_COUNT, millis(), REPORT_INTERVAL_SEC, resetDiagnostics);
  logPrintf("[TELEMETRY] Payload JSON:\n%s\n", payload.c_str());

  publishTelemetry(payload);
  logPrintf("Status: OK\n");
}

// ==================== SETUP & LOOP ====================

void setup() {
  // Ha xung CPU som nhat co the de giam dong dinh khi khoi dong qua cong USB.
  PowerManager::applyLowPowerClock(CPU_FREQ_MHZ);

  Serial.begin(115200);
  Serial0.begin(115200);
  delay(1500);

  logPrintf("\n==========================================\n");
  logPrintf("            AirSense ESP32-S3\n");
  logPrintf("        DHT22 + SCD40 + Wi-Fi & MQTT\n");
  logPrintf("   (SensorDriver Protocol v2 + PowerMgr)\n");
  logPrintf("==========================================\n");

  resetDiagnostics = PowerManager::recordResetReason();

  // Khoi tao lan luot tung cam bien voi khoang nghi de tranh dong inrush dong thoi.
  for (size_t i = 0; i < SENSOR_COUNT; i++) {
    sensors[i]->begin();
    delay(200);
  }

  telemetry.begin();
  commands.printStatus();

  // Nghi ngan truoc khi bat radio Wi-Fi RF calibration.
  delay(300);
  net.begin();
}

void loop() {
  commands.poll();
  net.loop();

  if (millis() - lastReport >= REPORT_INTERVAL_SEC * 1000UL) {
    lastReport = millis();
    reportCycle();
  }

  delay(10);
}

#include "system/power_manager.h"

#include <Preferences.h>
#include <esp_system.h>

#include "system/logger.h"

namespace {
const char *const NVS_NAMESPACE = "airsense_pwr";
const char *const NVS_BROWNOUT_KEY = "brownouts";
}  // namespace

namespace PowerManager {

const char *resetReasonName(int reason) {
  switch (reason) {
    case ESP_RST_POWERON:
      return "POWER_ON";
    case ESP_RST_EXT:
      return "EXTERNAL";
    case ESP_RST_SW:
      return "SOFTWARE";
    case ESP_RST_PANIC:
      return "PANIC";
    case ESP_RST_INT_WDT:
    case ESP_RST_TASK_WDT:
    case ESP_RST_WDT:
      return "WATCHDOG";
    case ESP_RST_DEEPSLEEP:
      return "DEEP_SLEEP";
    case ESP_RST_BROWNOUT:
      return "BROWNOUT";
    default:
      return "UNKNOWN";
  }
}

ResetDiagnostics recordResetReason() {
  ResetDiagnostics diagnostics;
  const int reason = static_cast<int>(esp_reset_reason());
  diagnostics.resetReason = resetReasonName(reason);

  Preferences prefs;
  prefs.begin(NVS_NAMESPACE, false);
  uint32_t brownouts = prefs.getUInt(NVS_BROWNOUT_KEY, 0);
  if (reason == ESP_RST_BROWNOUT) {
    brownouts++;
    prefs.putUInt(NVS_BROWNOUT_KEY, brownouts);
  }
  prefs.end();
  diagnostics.brownoutCount = brownouts;

  if (reason == ESP_RST_BROWNOUT) {
    logPrintf("[POWER] CANH BAO: lan khoi dong nay do BROWNOUT (sut ap). Tong: %u\n",
              static_cast<unsigned>(brownouts));
  } else {
    logPrintf("[POWER] Ly do reset: %s (brownout tich luy: %u)\n", diagnostics.resetReason,
              static_cast<unsigned>(brownouts));
  }
  return diagnostics;
}

void applyLowPowerClock(uint32_t cpuFrequencyMhz) {
  if (cpuFrequencyMhz < 80) {
    cpuFrequencyMhz = 80;  // Wi-Fi does not work below 80 MHz.
  }
  setCpuFrequencyMhz(cpuFrequencyMhz);
  logPrintf("[POWER] CPU clock: %u MHz\n", static_cast<unsigned>(getCpuFrequencyMhz()));
}

void clearBrownoutCount() {
  Preferences prefs;
  prefs.begin(NVS_NAMESPACE, false);
  prefs.putUInt(NVS_BROWNOUT_KEY, 0);
  prefs.end();
}

}  // namespace PowerManager

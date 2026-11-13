#pragma once

#include <Arduino.h>

// Power-related start-up policy and reset diagnostics.
//
// Brownout resets happen when the 3.3 V rail dips during current peaks
// (Wi-Fi RF calibration/TX ~300-500 mA, SCD40 measurement ~200 mA). Firmware
// can only lower and spread those peaks; a weak USB cable/port must be fixed
// in hardware (see docs/BROWNOUT.md).
struct ResetDiagnostics {
  const char *resetReason = "UNKNOWN";  // e.g. "POWER_ON", "BROWNOUT", "SOFTWARE"
  uint32_t brownoutCount = 0;           // persisted across reboots in NVS
};

namespace PowerManager {

// Read the reset reason and update the persistent brownout counter.
// Call once, as early as possible in setup().
ResetDiagnostics recordResetReason();

// Lower the CPU clock to reduce baseline current (Wi-Fi requires >= 80 MHz).
void applyLowPowerClock(uint32_t cpuFrequencyMhz);

// Clear the persistent brownout counter (serial command "brownout-reset").
void clearBrownoutCount();

const char *resetReasonName(int reason);

}  // namespace PowerManager

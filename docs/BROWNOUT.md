# ESP32-S3 Brownout Detector Troubleshooting & Mitigation

## 1. Root Cause (`Brownout detector was triggered`)

When the ESP32-S3 is powered through a laptop/PC USB port, short high-current spikes can cause the 3.3 V rail on the devkit to drop below the hardware brownout threshold (~2.43 V – 2.50 V):

- **Wi-Fi RF Calibration & TX Bursts**: ~350–500 mA peaks at boot (`WiFi.mode(WIFI_STA)` / `WiFi.begin()`).
- **SCD40 Photoacoustic Emitter**: ~200 mA pulsed current during CO₂ measurement cycles.
- **USB Cable / Port Voltage Drop**: Long/thin USB charging cables or unpowered hubs add series resistance (`I × R`), dropping 5 V input before the onboard 3.3 V LDO regulator.

---

## 2. Firmware Mitigations Implemented (`firmware/airsense_s3/`)

1. **CPU Frequency Scaling** ([`power_manager.cpp`](../firmware/airsense_s3/src/system/power_manager.cpp), [`device_constants.h`](../firmware/airsense_s3/include/config/device_constants.h)):
   - `PowerManager::applyLowPowerClock(CPU_FREQ_MHZ)` runs at the very start of `setup()` (default `160` MHz, clamped ≥ `80` MHz so Wi-Fi stays operational).
2. **Wi-Fi TX Power Limit + Modem Sleep** ([`connectivity.cpp`](../firmware/airsense_s3/src/connectivity/connectivity.cpp)):
   - Calls `WiFi.setSleep(true)` and `WiFi.setTxPower(WIFI_TX_POWER)` (`WIFI_POWER_8_5dBm`) immediately after `WiFi.mode(WIFI_STA)`.
3. **Staggered Initialization** ([`main.cpp`](../firmware/airsense_s3/src/main.cpp)):
   - Initializes each registered `SensorDriver` sequentially with `delay(200)` between sensors and `delay(300)` before starting Wi-Fi RF calibration.
4. **SCD40 Low-Power Periodic Mode** ([`scd40.cpp`](../firmware/airsense_s3/src/sensors/scd40.cpp)):
   - When `SCD40_LOW_POWER_MODE` is `true`, uses Sensirion command `0x21AC` (30-second periodic measurement) instead of `0x21B1` (5-second continuous mode).
5. **Brownout Reset Diagnostics & NVS Counter** ([`power_manager.cpp`](../firmware/airsense_s3/src/system/power_manager.cpp)):
   - `PowerManager::recordResetReason()` reads `esp_reset_reason()` at boot, persists cumulative `ESP_RST_BROWNOUT` counts in Flash NVS (`airsense_pwr`), and attaches `diagnostics: { resetReason, brownoutCount }` to telemetry so the dashboard alerts when a brownout occurred.
   - Serial command `brownout-reset` resets the persisted counter after fixing the power supply.

---

## 3. Recommended Hardware Fixes

If `brownoutCount` keeps increasing despite firmware mitigations:

1. **Replace the USB cable**: Use a short, thick data+power USB-C cable (22 AWG power wires) plugged directly into a motherboard USB 3.0 port rather than a front-panel or unpowered hub.
2. **Add decoupling capacitance**: Solder or plug a **470 µF – 1000 µF electrolytic capacitor** (+ **100 nF ceramic** in parallel) close to the ESP32-S3 `3V3`/`GND` (or `5V`/`GND`) rails to absorb transient Wi-Fi/SCD40 current spikes.
3. **Use an external 5 V supply**: Power the breadboard `5V`/SCD40/PMS7003 rail via a dedicated 5 V ≥ 1 A adapter with a common `GND` to the ESP32-S3 when debugging over USB.

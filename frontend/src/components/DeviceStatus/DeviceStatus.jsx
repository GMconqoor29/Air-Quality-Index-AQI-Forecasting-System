import { formatDateTime } from '../../utils/aqiHelpers';

const QUALITY_LABELS = {
  dht22: 'DHT22',
  scd40: 'SCD40',
  pms7003: 'PMS7003',
  bme280: 'BME280',
  sht30: 'Temp / RH',
  mq135: 'Gas',
  dust: 'Dust',
};

const ERROR_HINTS = {
  NO_RESPONSE: 'No response on data pin — check wiring, pull-up resistor, or sensor power.',
  NO_I2C_ACK: 'No I2C ACK at address — check SDA/SCL wiring and 3.3V power.',
  CRC_ERROR: 'I2C CRC-8 checksum failed — check cable length or electrical noise.',
  OUT_OF_RANGE: 'Value outside valid physical range — inspect or replace sensor.',
  FIRST_MEASUREMENT: 'Sensor is warming up and waiting for its first sample.',
  STALE_DATA: 'Sensor stopped updating new measurements.',
  NO_DATA: 'Data-ready flag timed out after warmup period.',
};

const EXTRA_CHANNEL_META = {
  pm25UgM3: { label: 'PM2.5 (Node)', unit: 'µg/m³' },
  dustEstimateUgM3: { label: 'PM2.5 Est.', unit: 'µg/m³' },
  pm10UgM3: { label: 'PM10 (Node)', unit: 'µg/m³' },
  pressureHpa: { label: 'Pressure (Node)', unit: 'hPa' },
  vocIndex: { label: 'VOC Index', unit: '' },
};

function formatMetric(value, unit, digits = 1) {
  return typeof value === 'number' ? `${value.toFixed(digits)}${unit ? ` ${unit}` : ''}` : '—';
}

function getExtraChannels(device) {
  const seen = new Set(['temperatureC', 'humidityPct', 'co2Ppm']);
  const extras = [];
  for (const entry of Object.values(device.sensors ?? {})) {
    if (!entry || entry.status !== 'VALID') continue;
    for (const [chName, chVal] of Object.entries(entry.channels ?? {})) {
      if (seen.has(chName) || typeof chVal !== 'number') continue;
      seen.add(chName);
      const meta = EXTRA_CHANNEL_META[chName] ?? { label: chName, unit: '' };
      extras.push({ key: chName, label: meta.label, value: formatMetric(chVal, meta.unit) });
    }
  }
  return extras;
}

/**
 * Live status of AirSense edge nodes (ESP32-S3 + extensible SensorDriver array)
 * reported through the backend's MQTT bridge.
 */
export default function DeviceStatus({ devices, mqtt }) {
  if (!devices || devices.length === 0) {
    return (
      <div className="device-empty" role="status">
        <p>No AirSense edge node has reported yet.</p>
        <p className="device-hint mono">
          {mqtt?.enabled
            ? `MQTT bridge ${mqtt.connected ? 'connected' : 'connecting'} · ${mqtt.topic}`
            : 'MQTT bridge disabled — set MQTT_ENABLED=true in .env'}
        </p>
      </div>
    );
  }

  return (
    <ul className="device-list">
      {devices.map((device) => {
        const errors = device.errors ?? {};
        const diag = device.diagnostics ?? {};
        const brownoutCount = Number(diag.brownoutCount || 0);
        const hasBrownout = diag.resetReason === 'BROWNOUT' || brownoutCount > 0;
        const faultySensors =
          Array.isArray(device.faultySensors) && device.faultySensors.length > 0
            ? device.faultySensors
            : Object.entries(device.quality ?? {})
                .filter(([, state]) => state === 'INVALID' || state === 'UNAVAILABLE')
                .map(([sensor, status]) => ({
                  sensor,
                  status,
                  error: errors[sensor] ?? null,
                }));
        const extraChannels = getExtraChannels(device);

        return (
          <li className="device-item" key={device.deviceId}>
            <div className="device-head">
              <span className="mono device-id">{device.deviceId}</span>
              <span className={`telemetry-status ${device.online ? 'is-live' : ''}`}>
                <span className="telemetry-status-dot" />
                {device.online ? 'ONLINE' : 'OFFLINE'}
              </span>
            </div>
            <dl className="device-grid mono">
              <div>
                <dt>Temperature</dt>
                <dd>{formatMetric(device.temperature, '°C')}</dd>
              </div>
              <div>
                <dt>Humidity</dt>
                <dd>{formatMetric(device.relativeHumidity, '%')}</dd>
              </div>
              <div>
                <dt>CO₂</dt>
                <dd>{typeof device.co2Ppm === 'number' ? `${device.co2Ppm} ppm` : '—'}</dd>
              </div>
              {extraChannels.map((ch) => (
                <div key={ch.key}>
                  <dt>{ch.label}</dt>
                  <dd>{ch.value}</dd>
                </div>
              ))}
              <div>
                <dt>Power / Reset</dt>
                <dd>
                  {diag.resetReason
                    ? hasBrownout
                      ? `${diag.resetReason} (×${brownoutCount})`
                      : diag.resetReason
                    : '—'}
                </dd>
              </div>
              <div>
                <dt>Sequence</dt>
                <dd>#{device.sequence ?? '—'}</dd>
              </div>
              <div>
                <dt>Clock</dt>
                <dd>{device.timeQuality ?? '—'}</dd>
              </div>
              <div>
                <dt>Transport</dt>
                <dd>{(device.transport ?? '—').toUpperCase()}</dd>
              </div>
              <div>
                <dt>Last seen</dt>
                <dd>{formatDateTime(device.lastSeen)}</dd>
              </div>
            </dl>
            <div className="device-quality">
              {Object.entries(device.quality ?? {}).map(([sensor, state]) => {
                const errCode = errors[sensor] ?? device.sensors?.[sensor]?.error;
                const chipClass =
                  state === 'VALID'
                    ? 'is-valid'
                    : state === 'WARMING_UP'
                      ? 'is-warming'
                      : 'is-fault';
                return (
                  <span key={sensor} className={`device-chip mono ${chipClass}`}>
                    {QUALITY_LABELS[sensor] ?? sensor.toUpperCase()}: {state}
                    {errCode ? ` · ${errCode}` : ''}
                  </span>
                );
              })}
            </div>

            {(faultySensors.length > 0 || hasBrownout) && (
              <div className="device-fault-box" role="alert">
                {faultySensors.map((f) => {
                  const label = QUALITY_LABELS[f.sensor] ?? String(f.sensor).toUpperCase();
                  const hint = f.error ? ERROR_HINTS[f.error] : null;
                  return (
                    <div key={f.sensor} className="device-fault-row">
                      <span className="mono">
                        [{label} · {f.status}
                        {f.error ? ` / ${f.error}` : ''}]
                      </span>{' '}
                      {hint ?? 'Sensor failed validation and was excluded from fusion.'}
                    </div>
                  );
                })}
                {hasBrownout && (
                  <div className="device-fault-row">
                    <span className="mono">
                      [POWER · {diag.resetReason ?? 'BROWNOUT'} ×{brownoutCount}]
                    </span>{' '}
                    3.3V voltage dip detected during USB boot/Wi-Fi TX. Use a shorter USB data cable, powered hub, or external 5V supply.
                  </div>
                )}
              </div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import DeviceStatus from './DeviceStatus';

describe('DeviceStatus', () => {
  it('renders empty MQTT fallback state when no devices are connected', () => {
    render(<DeviceStatus devices={[]} mqtt={{ enabled: false }} />);
    expect(screen.getByText('No AirSense edge node has reported yet.')).toBeInTheDocument();
    expect(screen.getByText(/MQTT bridge disabled/i)).toBeInTheDocument();
  });

  it('renders CO2, Power/Reset diagnostics, extra extensible channels, sensor chips, and fault box', () => {
    const devices = [
      {
        deviceId: 'airsense-dhbk-01',
        stationId: 'dhbk-hanoi',
        online: true,
        ageSeconds: 12,
        rssiDbm: -54,
        firmware: '2.1.0-dht22-scd40',
        temperature: 28.5,
        relativeHumidity: 64.2,
        co2Ppm: 742,
        sensors: {
          dht22: { status: 'VALID', channels: { temperatureC: 28.5, humidityPct: 64.2 } },
          scd40: { status: 'WARMING_UP', channels: { co2Ppm: 742 } },
          pms7003: { status: 'VALID', channels: { pm25UgM3: 31.4 } },
          bme280: { status: 'VALID', channels: { pressureHpa: 1012.3 } },
        },
        quality: {
          dht22: 'VALID',
          scd40: 'WARMING_UP',
          pms7003: 'INVALID',
          mq135: 'UNAVAILABLE',
        },
        errors: {
          pms7003: 'NO_RESPONSE',
          mq135: 'OUT_OF_RANGE',
        },
        faultySensors: [
          {
            sensor: 'pms7003',
            status: 'INVALID',
            error: 'NO_RESPONSE',
          },
        ],
        diagnostics: {
          resetReason: 'BROWNOUT',
          brownoutCount: 3,
          bootCount: 9,
        },
      },
    ];

    render(<DeviceStatus devices={devices} mqtt={{ enabled: true, connected: true }} />);

    expect(screen.getByText('airsense-dhbk-01')).toBeInTheDocument();
    expect(screen.getByText('28.5 °C')).toBeInTheDocument();
    expect(screen.getByText('64.2 %')).toBeInTheDocument();
    expect(screen.getByText('742 ppm')).toBeInTheDocument();
    expect(screen.getByText(/Power \/ Reset/i)).toBeInTheDocument();
    expect(screen.getByText('BROWNOUT (×3)')).toBeInTheDocument();

    // Extra extensible sensor channels beyond core T/RH/CO2
    expect(screen.getByText('PM2.5 (Node)')).toBeInTheDocument();
    expect(screen.getByText('31.4 µg/m³')).toBeInTheDocument();
    expect(screen.getByText('Pressure (Node)')).toBeInTheDocument();
    expect(screen.getByText('1012.3 hPa')).toBeInTheDocument();

    // Sensor health chips and error codes
    expect(screen.getByText(/DHT22:\s*VALID/i)).toBeInTheDocument();
    expect(screen.getByText(/SCD40:\s*WARMING_UP/i)).toBeInTheDocument();
    expect(screen.getAllByText(/NO_RESPONSE/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/OUT_OF_RANGE/)).toBeInTheDocument();

    // Active fault box hints + brownout advisory
    expect(
      screen.getByText(/No response on data pin — check wiring, pull-up resistor, or sensor power/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/3\.3V voltage dip detected during USB boot\/Wi-Fi TX/i)).toBeInTheDocument();
  });
});

import { render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import { useDashboardData } from './hooks/useDashboardData';
import * as aqiApi from './api/aqiApi';

vi.mock('./hooks/useDashboardData', () => ({
  useDashboardData: vi.fn(),
}));

vi.mock('./api/aqiApi', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    fetchForecast: vi.fn(async () => ({
      predicted_aqi: 66,
      model_used: 'LightGBM',
      confidence_interval: [58, 74],
      horizon: 1,
      source: 'fused',
    })),
    fetchHistoricalData: vi.fn(async () => [
      { timestamp: '2026-11-13T09:00:00Z', aqi: 58, pm25: 15.0, predictedAqi: 60 },
      { timestamp: '2026-11-13T10:00:00Z', aqi: 62, pm25: 17.5, predictedAqi: 62 },
    ]),
  };
});

const baseHookReturn = {
  current: {
    aqi: 62,
    category: 'Moderate',
    timestamp: '2026-11-13T10:00:00Z',
    source: 'fused',
    pm25: 17.5,
    pm10: 30.0,
    temperature: 27.1,
    relativeHumidity: 60.5,
    pressure: 1012.0,
    co2Ppm: 640,
  },
  historical: [
    { timestamp: '2026-11-13T09:00:00Z', aqi: 58, pm25: 15.0, predictedAqi: 60 },
    { timestamp: '2026-11-13T10:00:00Z', aqi: 62, pm25: 17.5, predictedAqi: 62 },
  ],
  modelComparison: [
    { model: 'LightGBM', rmse: 4.1, mae: 2.9, peakRecall: 0.91, peakMAE: 3.5, amse: 42.0 },
  ],
  alerts: [],
  deviceInfo: { devices: [], mqtt: { enabled: true, connected: true } },
  sensorTelemetry: [{ timestamp: '2026-11-13T10:00:00Z', co2Ppm: 640 }],
  loading: false,
  refreshing: false,
  error: null,
  lastUpdated: new Date('2026-11-13T10:00:00Z'),
  autoRefresh: true,
  setAutoRefresh: vi.fn(),
  refresh: vi.fn(),
};

describe('App alert banners', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('shows Sensor Fault Detected and ESP32 Power Warning banners when an online device has faults and brownouts', async () => {
    useDashboardData.mockReturnValue({
      ...baseHookReturn,
      deviceInfo: {
        mqtt: { enabled: true, connected: true },
        devices: [
          {
            deviceId: 'esp32-s3-dhbk',
            online: true,
            temperature: 27.1,
            relativeHumidity: 60.5,
            co2Ppm: 640,
            quality: { dht22: 'VALID', scd40: 'INVALID' },
            errors: { scd40: 'NO_I2C_ACK' },
            faultySensors: [
              { sensor: 'scd40', status: 'INVALID', error: 'NO_I2C_ACK' },
            ],
            diagnostics: { resetReason: 'BROWNOUT', brownoutCount: 2 },
          },
        ],
      },
    });

    render(<App />);

    expect(screen.getByText(/Sensor Fault Detected:/i)).toBeInTheDocument();
    expect(screen.getByText(/ESP32 Power Warning \(Brownout\):/i)).toBeInTheDocument();
    expect(screen.queryByText(/Edge Node Offline:/i)).not.toBeInTheDocument();
    await waitFor(() => expect(aqiApi.fetchHistoricalData).toHaveBeenCalled());
  });

  it('shows Edge Node Offline banner without stale Sensor Fault banner when device is offline', async () => {
    useDashboardData.mockReturnValue({
      ...baseHookReturn,
      deviceInfo: {
        mqtt: { enabled: true, connected: true },
        devices: [
          {
            deviceId: 'esp32-s3-dhbk',
            online: false,
            ageSeconds: 240,
            temperature: 27.1,
            quality: { dht22: 'INVALID', scd40: 'UNAVAILABLE' },
            errors: { dht22: 'NO_RESPONSE' },
            faultySensors: [{ sensor: 'dht22', status: 'INVALID', error: 'NO_RESPONSE' }],
            diagnostics: { resetReason: 'BROWNOUT', brownoutCount: 4 },
          },
        ],
      },
    });

    render(<App />);

    expect(screen.getByText(/Edge Node Offline:/i)).toBeInTheDocument();
    expect(screen.queryByText(/Sensor Fault Detected:/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/ESP32 Power Warning \(Brownout\):/i)).not.toBeInTheDocument();
    await waitFor(() => expect(aqiApi.fetchHistoricalData).toHaveBeenCalled());
  });

  it('shows backend error banner when dashboard data fails to load', async () => {
    useDashboardData.mockReturnValue({
      ...baseHookReturn,
      error: 'Network Error',
    });

    render(<App />);

    expect(screen.getByText(/Could not load dashboard data: Network Error/i)).toBeInTheDocument();
    await waitFor(() => expect(aqiApi.fetchHistoricalData).toHaveBeenCalled());
  });
});

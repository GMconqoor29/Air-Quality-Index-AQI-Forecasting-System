import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as aqiApi from '../api/aqiApi';
import { useDashboardData } from './useDashboardData';

vi.mock('../api/aqiApi', () => ({
  fetchCurrentReading: vi.fn(),
  fetchHistoricalData: vi.fn(),
  fetchModelComparison: vi.fn(),
  fetchAlertHistory: vi.fn(),
  fetchDevices: vi.fn(),
  fetchSensorTelemetry: vi.fn(),
  syncTelemetryBackend: vi.fn(),
}));

describe('useDashboardData', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
    aqiApi.fetchHistoricalData.mockResolvedValue([]);
    aqiApi.fetchModelComparison.mockResolvedValue([]);
    aqiApi.fetchAlertHistory.mockResolvedValue([]);
    aqiApi.fetchDevices.mockResolvedValue({ devices: [], mqtt: { enabled: false } });
    aqiApi.fetchSensorTelemetry.mockResolvedValue([]);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('surfaces backend error then auto-recovers within 3s once backend comes online', async () => {
    aqiApi.fetchCurrentReading
      .mockRejectedValueOnce(new Error('Request failed with status code 500'))
      .mockResolvedValueOnce({ aqi: 42, source: 'fused' });

    const { result } = renderHook(() => useDashboardData(48));

    await act(async () => {
      await Promise.resolve();
    });

    expect(result.current.error).toBe('Request failed with status code 500');
    expect(result.current.loading).toBe(false);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000);
    });

    expect(result.current.error).toBeNull();
    expect(result.current.current).toEqual({ aqi: 42, source: 'fused' });
    expect(aqiApi.fetchCurrentReading).toHaveBeenCalledTimes(2);
  });
});

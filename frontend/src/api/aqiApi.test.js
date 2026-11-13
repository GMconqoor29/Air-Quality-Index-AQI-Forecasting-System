import { afterEach, describe, expect, it, vi } from 'vitest';
import api, {
  fetchAlertHistory,
  fetchCurrentReading,
  fetchDevices,
  fetchForecast,
  fetchHistoricalData,
  fetchModelComparison,
  fetchSensorTelemetry,
} from './aqiApi';

describe('aqiApi', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('defaults current, forecast, and historical requests to source=fused', async () => {
    const historicalRows = [{ timestamp: '2026-11-13T00:00:00Z', aqi: 42, source: 'fused' }];
    const getSpy = vi.spyOn(api, 'get').mockImplementation(async (url) => {
      if (url === '/current') {
        return { data: { aqi: 42, source: 'fused' } };
      }
      if (url === '/forecast') {
        return { data: { predicted_aqi: 45, horizon: 6, source: 'fused' } };
      }
      if (url === '/historical') {
        return { data: historicalRows };
      }
      return { data: {} };
    });

    const current = await fetchCurrentReading();
    const forecast = await fetchForecast({ horizon: 6, model: 'XGBoost' });
    const historical = await fetchHistoricalData(24, 'LightGBM');

    expect(getSpy).toHaveBeenNthCalledWith(1, '/current', { params: { source: 'fused' } });
    expect(getSpy).toHaveBeenNthCalledWith(2, '/forecast', {
      params: { horizon: 6, model: 'XGBoost', source: 'fused' },
    });
    expect(getSpy).toHaveBeenNthCalledWith(3, '/historical', {
      params: { hours: 24, model: 'LightGBM', source: 'fused' },
    });
    expect(current.source).toBe('fused');
    expect(forecast.source).toBe('fused');
    expect(historical).toEqual(historicalRows);
  });

  it('propagates backend errors instead of silently returning mock data', async () => {
    const networkErr = new Error('Backend offline');
    vi.spyOn(api, 'get').mockRejectedValue(networkErr);

    await expect(fetchCurrentReading()).rejects.toThrow('Backend offline');
    await expect(fetchHistoricalData(48)).rejects.toThrow('Backend offline');
    await expect(fetchForecast()).rejects.toThrow('Backend offline');
    await expect(fetchModelComparison()).rejects.toThrow('Backend offline');
    await expect(fetchAlertHistory()).rejects.toThrow('Backend offline');
  });

  it('fetches sensor telemetry with optional deviceId and unwraps items array', async () => {
    const rows = [
      { deviceId: 'esp32s3-01', co2Ppm: 620, temperatureC: 27.4, humidityPct: 68.1 },
    ];
    const getSpy = vi.spyOn(api, 'get').mockResolvedValue({ data: { items: rows } });

    const items = await fetchSensorTelemetry('esp32s3-01', 60);
    expect(getSpy).toHaveBeenCalledWith('/sensor-telemetry', {
      params: { deviceId: 'esp32s3-01', limit: 60 },
    });
    expect(items).toEqual(rows);

    getSpy.mockResolvedValueOnce({ data: {} });
    const fallbackItems = await fetchSensorTelemetry();
    expect(getSpy).toHaveBeenLastCalledWith('/sensor-telemetry', {
      params: { limit: 120 },
    });
    expect(fallbackItems).toEqual([]);
  });

  it('returns empty device fallback when fetchDevices fails', async () => {
    vi.spyOn(api, 'get').mockRejectedValue(new Error('503 Service Unavailable'));

    const res = await fetchDevices();
    expect(res).toEqual({ devices: [], mqtt: { enabled: false } });
  });
});

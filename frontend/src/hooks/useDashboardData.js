import { useCallback, useEffect, useRef, useState } from 'react';
import {
  fetchAlertHistory,
  fetchCurrentReading,
  fetchDevices,
  fetchHistoricalData,
  fetchModelComparison,
  fetchSensorTelemetry,
  syncTelemetryBackend,
} from '../api/aqiApi';

const REFRESH_INTERVAL_MS = 30_000; // Matches ESP32 REPORT_INTERVAL_SEC (30s)
const ERROR_RETRY_INTERVAL_MS = 3_000; // Fast auto-recovery while backend is warming up
const DEFAULT_HOURS = 168; // 7 days, enough for every chart range

/**
 * Central data hook for the dashboard. Loads the current fused reading,
 * historical series, model comparison, alert history, edge device status,
 * and sub-hourly CO2/sensor telemetry in parallel.
 */
export function useDashboardData(hours = DEFAULT_HOURS) {
  const [current, setCurrent] = useState(null);
  const [historical, setHistorical] = useState([]);
  const [modelComparison, setModelComparison] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [deviceInfo, setDeviceInfo] = useState({ devices: [], mqtt: { enabled: false } });
  const [sensorTelemetry, setSensorTelemetry] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [lastUpdated, setLastUpdated] = useState(null);
  const [autoRefresh, setAutoRefresh] = useState(true);

  const inFlight = useRef(false);

  const load = useCallback(
    async (isRefresh = false) => {
      if (inFlight.current) return;
      inFlight.current = true;
      if (isRefresh) setRefreshing(true);
      try {
        const [current, historical, modelComparison, alerts, deviceInfo, sensorTelemetry] =
          await Promise.all([
            fetchCurrentReading(),
            fetchHistoricalData(hours),
            fetchModelComparison(),
            fetchAlertHistory(),
            fetchDevices(),
            fetchSensorTelemetry(null, 120).catch(() => []),
          ]);
        setCurrent(current);
        setHistorical(historical);
        setModelComparison(modelComparison);
        setAlerts(alerts);
        setDeviceInfo(deviceInfo);
        setSensorTelemetry(sensorTelemetry);
        setError(null);
        setLastUpdated(new Date());
      } catch (err) {
        setError(err?.message || 'Unable to load data from backend.');
      } finally {
        setLoading(false);
        setRefreshing(false);
        inFlight.current = false;
      }
    },
    [hours],
  );

  useEffect(() => {
    load(false);
  }, [load]);

  useEffect(() => {
    if (!autoRefresh) return;
    const delayMs = error ? ERROR_RETRY_INTERVAL_MS : REFRESH_INTERVAL_MS;
    const id = setInterval(() => load(true), delayMs);
    return () => clearInterval(id);
  }, [autoRefresh, error, load]);

  const refresh = useCallback(async () => {
    setRefreshing(true);
    try {
      await syncTelemetryBackend();
    } catch {
      // Proceed to load so load() reports exact backend error if unreachable.
    }
    return load(true);
  }, [load]);

  return {
    current,
    historical,
    modelComparison,
    alerts,
    deviceInfo,
    sensorTelemetry,
    loading,
    refreshing,
    error,
    lastUpdated,
    autoRefresh,
    setAutoRefresh,
    refresh,
  };
}

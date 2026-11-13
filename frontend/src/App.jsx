import { useState } from 'react';
import {
  FiActivity,
  FiAlertTriangle,
  FiBarChart2,
  FiCloud,
  FiCpu,
  FiInfo,
  FiMapPin,
  FiMenu,
  FiRefreshCw,
  FiTrendingUp,
} from 'react-icons/fi';
import { useDashboardData } from './hooks/useDashboardData';
import { useTheme } from './hooks/useTheme';
import Navbar from './components/Navbar/Navbar';
import Card from './components/Card/Card';
import AQIGauge from './components/AQIGauge/AQIGauge';
import SensorReadings from './components/SensorReadings/SensorReadings';
import SensorChart from './components/SensorChart/SensorChart';
import ModelComparison from './components/ModelComparison/ModelComparison';
import AlertPanel from './components/AlertPanel/AlertPanel';
import DeviceStatus from './components/DeviceStatus/DeviceStatus';
import { AQI_CATEGORIES, formatDateTime, getAQICategory } from './utils/aqiHelpers';
import './App.css';

const PAGE_META = {
  dashboard: {
    code: 'VIEW // 01',
    title: 'Atmospheric Telemetry & Horizon Forecast',
    subtitle: 'Real-time particulate index, 5-channel IoT sensor array, and neural/GBDT projections for Hanoi',
  },
  models: {
    code: 'VIEW // 02',
    title: 'Architecture Benchmark & Regime Trade-offs',
    subtitle: 'Holdout evaluation across 10 forecasting models on aggregate error (RMSE/MAE) vs. peak capture (AQI ≥ 200)',
  },
  alerts: {
    code: 'VIEW // 03',
    title: 'High-AQI Anomaly & Incident Log',
    subtitle: 'Chronological record of observed hazardous spikes and projected peak-regime threshold crossings',
  },
  about: {
    code: 'VIEW // 04',
    title: 'System Dossier & Forecasting Methodology',
    subtitle: 'Sensor tensor specification, asymmetric loss formulation, and US EPA breakpoint calibration',
  },
};

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const [activePage, setActivePage] = useState('dashboard');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const {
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
  } = useDashboardData(168);

  const meta = PAGE_META[activePage];
  const currentCategory = getAQICategory(current?.aqi);
  const devices = deviceInfo?.devices ?? [];
  const primaryDevice = devices[0];

  const offlineDevices = devices.filter((dev) => dev.online === false);

  const sensorFaults = devices
    .filter((dev) => dev.online !== false)
    .flatMap((dev) => {
      const entries =
        Array.isArray(dev.faultySensors) && dev.faultySensors.length > 0
          ? dev.faultySensors
          : Object.entries(dev.quality ?? {})
              .filter(([, state]) => state === 'INVALID' || state === 'UNAVAILABLE')
              .map(([sensor, status]) => ({
                sensor,
                status,
                error: dev.errors?.[sensor] ?? null,
              }));
      return entries.map((item) => ({
        deviceId: dev.deviceId,
        sensor: item.sensor,
        status: item.status,
        error: item.error,
      }));
    });

  const brownoutDevices = devices
    .filter((dev) => dev.online !== false)
    .filter((dev) => {
      const diag = dev.diagnostics ?? {};
      return diag.resetReason === 'BROWNOUT' || Number(diag.brownoutCount || 0) > 0;
    });

  return (
    <div
      className="app"
      style={{ '--ambient-aqi-color': currentCategory.color }}
    >
      <div className="app-content">
        <Navbar
          activePage={activePage}
          onNavigate={setActivePage}
          theme={theme}
          onToggleTheme={toggleTheme}
          autoRefresh={autoRefresh}
          onToggleAutoRefresh={() => setAutoRefresh((v) => !v)}
          refreshing={refreshing}
          lastUpdated={lastUpdated}
          currentAqi={current?.aqi}
          alertCount={alerts.length}
          devices={devices}
          mqtt={deviceInfo?.mqtt}
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
        />

        <main className="main-content">
          {/* Top Atmospheric Telemetry Ribbon */}
          <div className="telemetry-ribbon mono" aria-label="Station metadata">
            <div className="telemetry-ribbon-group">
              <span className="telemetry-pill">
                <FiMapPin aria-hidden="true" />
                HANOI BASIN (ĐHBK) · 21.0056°N 105.8433°E
              </span>
              <span className="telemetry-sep">/</span>
              <span className="telemetry-item">TENSOR: 48H × 7 CHANNELS</span>
              <span className="telemetry-sep">/</span>
              <span className="telemetry-item">HORIZON: T+1H</span>
              {primaryDevice && (
                <>
                  <span className="telemetry-sep">/</span>
                  <span className="telemetry-item">
                    {primaryDevice.deviceId} · {primaryDevice.online ? 'ONLINE' : 'OFFLINE'} · SEQ #
                    {primaryDevice.sequence ?? '—'}
                  </span>
                </>
              )}
            </div>
            <div className="telemetry-ribbon-group">
              {lastUpdated && (
                <span className="telemetry-item">
                  LAST SYNC: {formatDateTime(lastUpdated)}
                </span>
              )}
              <span className={`telemetry-status ${autoRefresh ? 'is-live' : ''}`}>
                <span className="telemetry-status-dot" />
                {autoRefresh ? 'STREAM ACTIVE' : 'STREAM PAUSED'}
              </span>
            </div>
          </div>

          <header className="page-header">
            <div className="page-header-title">
              <div className="page-kicker-row">
                <button
                  type="button"
                  className="btn btn-ghost btn-icon menu-btn"
                  onClick={() => setSidebarOpen(true)}
                  aria-label="Open navigation menu"
                >
                  <FiMenu aria-hidden="true" />
                </button>
                <span className="page-kicker mono">{meta.code}</span>
              </div>
              <h1 className="page-title">{meta.title}</h1>
              <p className="page-subtitle">{meta.subtitle}</p>
            </div>
            <div className="page-actions">
              <button
                type="button"
                className="btn mono"
                onClick={refresh}
                disabled={refreshing}
              >
                <FiRefreshCw className={refreshing ? 'spinner' : ''} aria-hidden="true" />
                {refreshing ? 'SYNCING…' : 'SYNC TELEMETRY'}
              </button>
            </div>
          </header>

          {error && (
            <div className="banner banner-error" role="alert">
              Could not load dashboard data: {error}. The most recently loaded readings are retained where available.
            </div>
          )}

          {offlineDevices.length > 0 && (
            <div className="banner banner-warning" role="status">
              <strong>
                <FiInfo aria-hidden="true" /> Edge Node Offline:{' '}
              </strong>
              {offlineDevices
                .map((d) => {
                  const mins = Math.max(1, Math.floor((d.secondsSinceLastSeen || 0) / 60));
                  return `${d.deviceId} (last seen ${mins}m ago)`;
                })
                .join(' | ')}
            </div>
          )}

          {sensorFaults.length > 0 && (
            <div className="banner banner-error" role="alert">
              <strong>
                <FiAlertTriangle aria-hidden="true" /> Sensor Fault Detected:{' '}
              </strong>
              {sensorFaults
                .map(
                  (f) =>
                    `${f.deviceId} · ${String(f.sensor).toUpperCase()} (${f.status}${
                      f.error ? ` — ${f.error}` : ''
                    })`
                )
                .join(' | ')}
            </div>
          )}

          {brownoutDevices.length > 0 && (
            <div className="banner banner-warning" role="status">
              <strong>
                <FiInfo aria-hidden="true" /> ESP32 Power Warning (Brownout):{' '}
              </strong>
              {brownoutDevices
                .map((d) => {
                  const diag = d.diagnostics ?? {};
                  return `${d.deviceId} (${diag.resetReason ?? 'BROWNOUT'}, total resets: ${
                    diag.brownoutCount ?? 0
                  })`;
                })
                .join(' | ')}{' '}
              — Check USB cable quality / use external 5V power or add a 470 µF–1000 µF capacitor on 3.3V/5V.
            </div>
          )}

          <div className="page-body fade-in" key={activePage}>
            {activePage === 'dashboard' && (
              <DashboardPage
                current={current}
                historical={historical}
                deviceInfo={deviceInfo}
                sensorTelemetry={sensorTelemetry}
                loading={loading}
                error={error}
                onViewModels={() => setActivePage('models')}
              />
            )}

            {activePage === 'models' && (
              <Card
                code="MOD-BENCH"
                title="Holdout Architecture Leaderboard"
                subtitle="Chronological evaluation on ~30,300 hourly Hanoi observations (2022–2025)"
                icon={FiBarChart2}
                className="full-width-section"
              >
                <ModelComparison data={modelComparison} loading={loading} error={error} />
              </Card>
            )}

            {activePage === 'alerts' && (
              <Card
                code="MOD-ALERTS"
                title="Atmospheric Anomaly & Spike Log"
                subtitle="Events triggered when observed or projected AQI crosses US EPA critical thresholds"
                icon={FiAlertTriangle}
                className="full-width-section"
              >
                <AlertPanel alerts={alerts} loading={loading} error={error} />
              </Card>
            )}

            {activePage === 'about' && <AboutPage />}
          </div>
        </main>
      </div>
    </div>
  );
}

function DashboardPage({
  current,
  historical,
  deviceInfo,
  sensorTelemetry,
  loading,
  error,
  onViewModels,
}) {
  const primaryDevice = deviceInfo?.devices?.[0];
  return (
    <div className="dashboard-grid">
      <Card
        code="MOD-01"
        title="Current Atmospheric Index"
        subtitle="Instantaneous US-EPA AQI & 24-hour drift"
        icon={FiActivity}
      >
        <AQIGauge value={current?.aqi} current={current} historical={historical} />
      </Card>

      <Card
        code="MOD-02"
        title="IoT Sensor Array Telemetry"
        subtitle="Particulate matter, meteorology & SCD40 CO₂ (sparklines)"
        icon={FiCloud}
      >
        <SensorReadings
          current={current}
          historical={historical}
          co2Ppm={primaryDevice?.co2Ppm}
          sensorTelemetry={sensorTelemetry}
        />
      </Card>

      <Card
        code="MOD-03"
        title="AI Forecast & Historical Verification"
        subtitle="Synced model selector: 1-hour ahead projection, 90% CI & rolling Predicted vs. OpenAQ waveform"
        icon={FiTrendingUp}
        className="col-span-2"
      >
        <SensorChart
          data={historical}
          currentAqi={current?.aqi}
          loading={loading}
          error={error}
        />
      </Card>

      <Card
        code="MOD-04"
        title="AirSense Edge Node"
        subtitle="ESP32-S3 + DHT22/SCD40 over MQTT; fused with OpenAQ PM and Open-Meteo pressure"
        icon={FiCpu}
        className="col-span-2"
      >
        <DeviceStatus devices={deviceInfo.devices} mqtt={deviceInfo.mqtt} />
      </Card>
    </div>
  );
}

function AboutPage() {
  return (
    <div className="about">
      <Card
        code="SYS-01"
        title="Forecasting Pipeline Architecture"
        subtitle="End-to-end hourly inference from 48-hour multivariate IoT windows"
        icon={FiCpu}
        className="full-width-section"
      >
        <p>
          This observatory forecasts Hanoi’s hourly Air Quality Index (AQI) at the{' '}
          <strong>t+1h</strong> horizon from a sliding{' '}
          <strong>48-hour × 7-channel</strong> window of environmental sensor readings — fine
          particulate matter (PM₂.₅), coarse particulate matter (PM₁₀), ambient temperature,
          relative humidity, barometric pressure, cyclical hour-of-day, and month.
        </p>
        <p>
          Standard MSE-trained regressors systematically under-predict hazardous pollution episodes
          (<strong>AQI ≥ 200</strong>) where public-health consequences are most severe. Our system
          benchmarks 10 architectures against a persistence baseline, introducing Asymmetric MSE
          (AMSE) weighting, learned soft-gating, and a Two-Stage Peak Specialist.
        </p>

        <div className="pipeline-diagram">
          <div className="pipeline-stage">
            <span className="pipeline-step mono">STAGE 01 // INPUT TENSOR</span>
            <div className="pipeline-title">48h × 7 Sensor Window</div>
            <div className="pipeline-desc mono">PM2.5 · PM10 · T · RH · P · Hour · Month</div>
          </div>
          <div className="pipeline-stage-arrow mono">→</div>
          <div className="pipeline-stage">
            <span className="pipeline-step mono">STAGE 02 // REPRESENTATION</span>
            <div className="pipeline-title">336-Lag Flat vs. 1D-Conv / RNN</div>
            <div className="pipeline-desc mono">Chronological leakage-free split</div>
          </div>
          <div className="pipeline-stage-arrow mono">→</div>
          <div className="pipeline-stage">
            <span className="pipeline-step mono">STAGE 03 // SPECIALIST ROUTING</span>
            <div className="pipeline-title">Soft-Gate & Two-Stage Peak</div>
            <div className="pipeline-desc mono">AMSE penalty on AQI ≥ 200 regime</div>
          </div>
          <div className="pipeline-stage-arrow mono">→</div>
          <div className="pipeline-stage">
            <span className="pipeline-step mono">STAGE 04 // OUTPUT</span>
            <div className="pipeline-title">t+1h AQI + 90% CI</div>
            <div className="pipeline-desc mono">Calibrated EPA category & alerts</div>
          </div>
        </div>
      </Card>

      <Card
        code="SYS-02"
        title="US EPA Breakpoint & Health Advisory Matrix"
        subtitle="Standardized 6-tier categorization used across gauges, waveforms, and alerts"
        icon={FiActivity}
        className="full-width-section"
      >
        <div className="aqi-legend">
          {AQI_CATEGORIES.map((cat) => (
            <div
              className="aqi-legend-item"
              key={cat.level}
              style={{ borderLeftColor: cat.color }}
            >
              <div className="aqi-legend-top">
                <span className="aqi-legend-code mono" style={{ color: cat.color }}>
                  {cat.code}
                </span>
                <span className="aqi-legend-range mono">{cat.range} AQI</span>
              </div>
              <div className="aqi-legend-label">{cat.label}</div>
              <p className="aqi-legend-desc">{cat.description}</p>
              <p className="aqi-legend-advice">{cat.advice}</p>
            </div>
          ))}
        </div>
      </Card>

      <div className="dashboard-grid">
        <Card
          code="SYS-03"
          title="Evaluated Model Families"
          subtitle="From naive persistence to attention hybrids"
          icon={FiBarChart2}
        >
          <ul className="about-list">
            <li>
              <strong>Recurrent Baselines:</strong> Base LSTM, Stacked 2-layer LSTM, and single-layer
              GRU implemented in PyTorch.
            </li>
            <li>
              <strong>Gradient Boosted Trees:</strong> Untuned and Optuna-tuned XGBoost operating on
              flattened 48×7 (336-feature) lag vectors.
            </li>
            <li>
              <strong>Conv-Attention Hybrids:</strong> 1D-CNN feature extractors coupled with GRU/LSTM
              and temporal attention for short-range spike motifs.
            </li>
            <li>
              <strong>Asymmetric & Two-Stage Specialists:</strong> AQI-weighted AMSE soft-gated
              ensemble and a two-stage peak classifier + specialist regressor (90.4% peak recall).
            </li>
          </ul>
        </Card>

        <Card
          code="SYS-04"
          title="Dataset & Telemetry Provenance"
          subtitle="Hanoi urban basin corpus (2022–2025)"
          icon={FiCloud}
        >
          <p>
            Model training and evaluation span Hanoi from <strong>2022-01-13</strong> to{' '}
            <strong>2025-06-30</strong> on an hourly grid (~30,300 observations), capturing winter
            thermal inversions and seasonal monsoon transitions.
          </p>
          <p>
            Live inference fuses reference air-quality observations (OpenAQ v3 Location 4946813 -
            ĐHBK & Open-Meteo pressure/weather) with real-time ESP32-S3 telemetry over MQTT (DHT22,
            SCD40 CO₂, and plug-and-play SensorDriver channels) via{' '}
            <code>src/serving/server.py</code>.
          </p>
        </Card>
      </div>
    </div>
  );
}

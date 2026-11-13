import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import SensorReadings from './SensorReadings';

describe('SensorReadings', () => {
  it('renders all 6 pollutant/environment tiles including Indoor CO2 (SCD40)', () => {
    const current = {
      pm25: 28.4,
      pm10: 46.2,
      temperature: 27.6,
      relativeHumidity: 65.1,
      pressure: 1011.8,
      co2Ppm: 815,
    };

    const historical = [
      {
        timestamp: '2026-11-13T08:00:00Z',
        pm25: 20.0,
        pm10: 40.0,
        temperature: 25.0,
        relativeHumidity: 60.0,
        pressure: 1010.0,
      },
      {
        timestamp: '2026-11-13T09:00:00Z',
        pm25: 30.0,
        pm10: 50.0,
        temperature: 28.0,
        relativeHumidity: 70.0,
        pressure: 1013.0,
      },
    ];

    const sensorTelemetry = [
      { timestamp: '2026-11-13T08:00:00Z', co2Ppm: 690 },
      { timestamp: '2026-11-13T09:00:00Z', co2Ppm: 815 },
    ];

    render(
      <SensorReadings
        current={current}
        historical={historical}
        co2Ppm={815}
        sensorTelemetry={sensorTelemetry}
      />
    );

    expect(screen.getByText('Fine Particulate')).toBeInTheDocument();
    expect(screen.getByText('28.4')).toBeInTheDocument();
    expect(screen.getByText('Coarse Particulate')).toBeInTheDocument();
    expect(screen.getByText('46.2')).toBeInTheDocument();
    expect(screen.getByText('Ambient Temp')).toBeInTheDocument();
    expect(screen.getByText('27.6')).toBeInTheDocument();
    expect(screen.getByText('Relative Humidity')).toBeInTheDocument();
    expect(screen.getByText('65.1')).toBeInTheDocument();
    expect(screen.getByText('Barometric Press.')).toBeInTheDocument();
    expect(screen.getByText('1011.8')).toBeInTheDocument();
    expect(screen.getByText('Indoor CO₂ (SCD40)')).toBeInTheDocument();
    expect(screen.getByText('815')).toBeInTheDocument();
    expect(screen.getByText('ppm')).toBeInTheDocument();
  });
});

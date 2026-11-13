import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import AlertPanel from './AlertPanel';

describe('AlertPanel', () => {
  const sampleAlerts = [
    {
      id: 'hw-1',
      type: 'sensor_fault',
      timestamp: '2026-11-13T10:00:00Z',
      message: 'Failed to read DHT22 temperature/humidity',
    },
    {
      id: 'hw-2',
      type: 'hardware_brownout',
      timestamp: '2026-11-13T09:50:00Z',
      message: 'Voltage drop triggered brownout reset',
    },
    {
      id: 'hw-3',
      type: 'device_offline',
      timestamp: '2026-11-13T09:40:00Z',
      message: 'No heartbeat for 180s',
    },
    {
      id: 'crit-1',
      type: 'hazardous',
      aqiValue: 315,
      timestamp: '2026-11-13T09:30:00Z',
      message: 'AQI reached 315',
    },
    {
      id: 'warn-1',
      type: 'forecast_high',
      aqiValue: 168,
      timestamp: '2026-11-13T09:20:00Z',
      message: 'Projected AQI 168 in +3h',
    },
  ];

  it('classifies hardware alerts separately with SEN-404, PWR-503, and DEV-408 codes and accurate summary counts', () => {
    render(<AlertPanel alerts={sampleAlerts} loading={false} error={null} />);

    expect(screen.getByText('3 HARDWARE · 1 CRITICAL · 1 PROJECTED')).toBeInTheDocument();
    expect(screen.getByText('SEN-404')).toBeInTheDocument();
    expect(screen.getByText('PWR-503')).toBeInTheDocument();
    expect(screen.getByText('DEV-408')).toBeInTheDocument();
    expect(screen.getByText('ALT-301')).toBeInTheDocument();
    expect(screen.getByText('PRJ-200')).toBeInTheDocument();
  });

  it('filters alerts by Hardware & Sensors, Critical (AQI), and AQI Warnings tabs', () => {
    render(<AlertPanel alerts={sampleAlerts} loading={false} error={null} />);

    fireEvent.click(screen.getByRole('button', { name: 'Hardware & Sensors' }));
    expect(screen.getByText('Failed to read DHT22 temperature/humidity')).toBeInTheDocument();
    expect(screen.getByText('Voltage drop triggered brownout reset')).toBeInTheDocument();
    expect(screen.getByText('No heartbeat for 180s')).toBeInTheDocument();
    expect(screen.queryByText('AQI reached 315')).not.toBeInTheDocument();
    expect(screen.queryByText('Projected AQI 168 in +3h')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Critical (AQI)' }));
    expect(screen.getByText('AQI reached 315')).toBeInTheDocument();
    expect(screen.queryByText('Failed to read DHT22 temperature/humidity')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'AQI Warnings' }));
    expect(screen.getByText('Projected AQI 168 in +3h')).toBeInTheDocument();
    expect(screen.queryByText('AQI reached 315')).not.toBeInTheDocument();
  });
});

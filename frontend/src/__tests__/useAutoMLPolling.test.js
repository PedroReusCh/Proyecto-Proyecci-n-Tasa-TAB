import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { automlService } from '../services/automlService';
import { useAutoMLPolling } from '../hooks/useAutoMLPolling';

describe('FE-08: Deduplicación y resiliencia en useAutoMLPolling', () => {
  let hiddenValue = false;

  beforeEach(() => {
    vi.useFakeTimers();
    hiddenValue = false;
    Object.defineProperty(document, 'hidden', {
      configurable: true,
      get: () => hiddenValue,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('omite setData cuando coinciden todos los campos clave de snapshot entre polls consecutivos', async () => {
    const firstPayload = {
      status: 'completed',
      cache_signature: 'sig_1_30',
      active_horizon: 30,
      exogenous_degraded: false,
      eda: { p_value: 0.42 },
      automl: { winner: 'LightGBM (Optuna)' },
      logs: ['[10:00:00] Torneo finalizado'],
    };
    const secondIdenticalPayload = {
      status: 'completed',
      cache_signature: 'sig_1_30',
      active_horizon: 30,
      exogenous_degraded: false,
      eda: { p_value: 0.42 },
      automl: { winner: 'LightGBM (Optuna)' },
      logs: ['[10:00:00] Torneo finalizado'],
    };

    const getStatusSpy = vi
      .spyOn(automlService, 'getStatus')
      .mockResolvedValueOnce(firstPayload)
      .mockResolvedValueOnce(secondIdenticalPayload);

    const { result, unmount } = renderHook(() => useAutoMLPolling(30));

    await act(async () => {
      await Promise.resolve();
    });

    expect(getStatusSpy).toHaveBeenCalledTimes(1);
    const firstRef = result.current.data;
    expect(firstRef.cache_signature).toBe('sig_1_30');

    await act(async () => {
      vi.advanceTimersByTime(15000);
      await Promise.resolve();
    });

    expect(getStatusSpy).toHaveBeenCalledTimes(2);
    expect(result.current.data).toBe(firstRef);

    unmount();
  });

  it('actualiza estado cuando logs tiene longitud 500 pero cambia logs.at(-1)', async () => {
    const baseLogs = Array.from({ length: 500 }, (_, i) => `log-${i}`);
    const nextLogs = [...baseLogs.slice(1), 'log-500-nuevo'];

    vi.spyOn(automlService, 'getStatus')
      .mockResolvedValueOnce({
        status: 'running',
        cache_signature: 'sig_run',
        active_horizon: 30,
        exogenous_degraded: false,
        eda: null,
        automl: null,
        logs: baseLogs,
      })
      .mockResolvedValueOnce({
        status: 'running',
        cache_signature: 'sig_run',
        active_horizon: 30,
        exogenous_degraded: false,
        eda: null,
        automl: null,
        logs: nextLogs,
      });

    const { result, unmount } = renderHook(() => useAutoMLPolling(30));

    await act(async () => {
      await Promise.resolve();
    });

    const refBefore = result.current.data;
    expect(refBefore.logs).toHaveLength(500);
    expect(refBefore.logs.at(-1)).toBe('log-499');

    await act(async () => {
      vi.advanceTimersByTime(3000);
      await Promise.resolve();
    });

    expect(result.current.data).not.toBe(refBefore);
    expect(result.current.data.logs.at(-1)).toBe('log-500-nuevo');

    unmount();
  });

  it('actualiza estado si cambia exogenous_degraded, active_horizon, winner o eda.p_value', async () => {
    const base = {
      status: 'completed',
      cache_signature: 'sig_a',
      active_horizon: 30,
      exogenous_degraded: false,
      eda: { p_value: 0.1 },
      automl: { winner: 'ARIMA' },
      logs: ['ok'],
    };

    vi.spyOn(automlService, 'getStatus')
      .mockResolvedValueOnce(base)
      .mockResolvedValueOnce({ ...base, exogenous_degraded: true })
      .mockResolvedValueOnce({ ...base, exogenous_degraded: true, eda: { p_value: 0.2 } })
      .mockResolvedValueOnce({ ...base, exogenous_degraded: true, eda: { p_value: 0.2 }, automl: { winner: 'Prophet' } });

    const { result, unmount } = renderHook(() => useAutoMLPolling(30));

    await act(async () => {
      await Promise.resolve();
    });
    expect(result.current.data.exogenous_degraded).toBe(false);

    await act(async () => {
      vi.advanceTimersByTime(15000);
      await Promise.resolve();
    });
    expect(result.current.data.exogenous_degraded).toBe(true);

    await act(async () => {
      vi.advanceTimersByTime(15000);
      await Promise.resolve();
    });
    expect(result.current.data.eda.p_value).toBe(0.2);

    await act(async () => {
      vi.advanceTimersByTime(15000);
      await Promise.resolve();
    });
    expect(result.current.data.automl.winner).toBe('Prophet');

    unmount();
  });
});

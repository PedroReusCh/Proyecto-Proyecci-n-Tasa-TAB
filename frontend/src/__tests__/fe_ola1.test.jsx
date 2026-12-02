import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act, cleanup, renderHook } from '@testing-library/react';
import apiClient from '../services/apiClient';
import { automlService } from '../services/automlService';
import { useAutoMLPolling } from '../hooks/useAutoMLPolling';
import App from '../App';

// Mock liviano de Recharts para entorno JSDOM sin ResizeObserver real
vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => <div data-testid="recharts-container">{children}</div>,
  LineChart: ({ children }) => <div data-testid="line-chart">{children}</div>,
  Line: () => null,
  XAxis: () => null,
  YAxis: () => null,
  CartesianGrid: () => null,
  Tooltip: () => null,
  Legend: () => null,
}));

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe('FE-01: Cliente HTTP centralizado y servicio AutoML', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('configura baseURL "/api" y timeout de 15000 ms en apiClient', () => {
    expect(apiClient.defaults.baseURL).toBe('/api');
    expect(apiClient.defaults.timeout).toBe(15000);
  });

  it('automlService enruta endpoints relativos con horizon y timeouts extendidos (60000 ms en upload y sync Web)', async () => {
    const getSpy = vi.spyOn(apiClient, 'get').mockResolvedValue({ data: { status: 'idle' } });
    const postSpy = vi.spyOn(apiClient, 'post').mockResolvedValue({ data: { message: 'ok', started: true } });

    const controller = new AbortController();
    await automlService.getStatus(180, controller.signal);
    expect(getSpy).toHaveBeenCalledWith('/automl/status', {
      params: { horizon: 180 },
      signal: controller.signal,
    });

    await automlService.startTournament(90);
    expect(postSpy).toHaveBeenCalledWith('/automl/start', null, {
      params: { horizon: 90 },
    });

    await automlService.appendManual({ fecha: '01-03-2026', tasa_tab: 3.15 }, 180);
    expect(postSpy).toHaveBeenCalledWith(
      '/data/append-manual',
      { fecha: '01-03-2026', tasa_tab: 3.15 },
      { params: { horizon: 180 } }
    );

    const file = new File(['Fecha,Tasa_TAB\n2026-03-01,3.15\n'], 'tasas.csv', { type: 'text/csv' });
    await automlService.uploadFile(file, 180);
    expect(postSpy).toHaveBeenCalledWith(
      '/data/upload-file',
      expect.any(FormData),
      {
        params: { horizon: 180 },
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 60000,
      }
    );

    await automlService.importCbfExcel(180);
    expect(postSpy).toHaveBeenCalledWith('/data/import-cbf-excel', null, {
      params: { horizon: 180 },
    });

    await automlService.syncCbfWeb(180);
    expect(postSpy).toHaveBeenCalledWith('/data/sync-cbf-web', null, {
      params: { horizon: 180 },
      timeout: 60000,
    });
  });
});

describe('FE-02: Hook useAutoMLPolling sin race conditions ni fuga de timers', () => {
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

  it('usa un único setTimeout de 3000 ms en estado running y 15000 ms en idle/completed', async () => {
    const getStatusSpy = vi
      .spyOn(automlService, 'getStatus')
      .mockResolvedValue({ status: 'completed', eda: null, automl: null, logs: ['Listo'] })
      .mockResolvedValueOnce({ status: 'running', eda: null, automl: null, logs: ['Entrenando'] })
      .mockResolvedValueOnce({ status: 'completed', eda: null, automl: null, logs: ['Listo'] });

    const { result, unmount } = renderHook(() => useAutoMLPolling(30));

    await act(async () => {
      await Promise.resolve();
    });

    expect(getStatusSpy).toHaveBeenCalledTimes(1);
    expect(result.current.data.status).toBe('running');
    expect(vi.getTimerCount()).toBe(1);

    // No debe disparar antes de 3000 ms
    await act(async () => {
      vi.advanceTimersByTime(2900);
      await Promise.resolve();
    });
    expect(getStatusSpy).toHaveBeenCalledTimes(1);

    // A los 3000 ms dispara el segundo poll y cambia a completed (15000 ms)
    await act(async () => {
      vi.advanceTimersByTime(100);
      await Promise.resolve();
    });
    expect(getStatusSpy).toHaveBeenCalledTimes(2);
    expect(result.current.data.status).toBe('completed');
    expect(vi.getTimerCount()).toBe(1);

    // A los 3000 ms ya no dispara porque ahora está completed (15000 ms)
    await act(async () => {
      vi.advanceTimersByTime(5000);
      await Promise.resolve();
    });
    expect(getStatusSpy).toHaveBeenCalledTimes(2);

    await act(async () => {
      vi.advanceTimersByTime(10000);
      await Promise.resolve();
    });
    expect(getStatusSpy).toHaveBeenCalledTimes(3);

    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('cambia horizon 5 veces con respuestas fuera de orden, aborta peticiones previas y muestra solo el último horizon con 1 timer activo', async () => {
    const deferreds = {};
    const signals = {};

    vi.spyOn(automlService, 'getStatus').mockImplementation((horizon, signal) => {
      const d = createDeferred();
      deferreds[horizon] = d;
      signals[horizon] = signal;
      return d.promise;
    });

    const { result, rerender, unmount } = renderHook(({ h }) => useAutoMLPolling(h), {
      initialProps: { h: 30 },
    });

    for (const nextH of [7, 90, 180, 365]) {
      rerender({ h: nextH });
    }

    // Todas las peticiones previas deben haberse abortado menos la última (365)
    expect(signals[30].aborted).toBe(true);
    expect(signals[7].aborted).toBe(true);
    expect(signals[90].aborted).toBe(true);
    expect(signals[180].aborted).toBe(true);
    expect(signals[365].aborted).toBe(false);

    // Respuestas fuera de orden: primero resuelve 365, luego llegan tarde 30 y 180
    await act(async () => {
      deferreds[365].resolve({ status: 'completed', active_horizon: 365, eda: null, automl: null, logs: ['h=365'] });
      await Promise.resolve();
    });

    await act(async () => {
      deferreds[30].resolve({ status: 'completed', active_horizon: 30, eda: null, automl: null, logs: ['h=30'] });
      deferreds[180].resolve({ status: 'completed', active_horizon: 180, eda: null, automl: null, logs: ['h=180'] });
      await Promise.resolve();
    });

    expect(result.current.data.active_horizon).toBe(365);
    expect(result.current.data.logs).toEqual(['h=365']);
    expect(vi.getTimerCount()).toBe(1);

    unmount();
  });

  it('pausa polling cuando document.hidden es true y reanuda al volver visible', async () => {
    const getStatusSpy = vi
      .spyOn(automlService, 'getStatus')
      .mockResolvedValue({ status: 'idle', eda: null, automl: null, logs: [] });

    const { unmount } = renderHook(() => useAutoMLPolling(30));

    await act(async () => {
      await Promise.resolve();
    });
    expect(getStatusSpy).toHaveBeenCalledTimes(1);

    // Ocultar pestaña
    hiddenValue = true;
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'));
    });
    expect(vi.getTimerCount()).toBe(0);

    // Avanzar 60 segundos mientras la pestaña está oculta: 0 peticiones
    await act(async () => {
      vi.advanceTimersByTime(60000);
      await Promise.resolve();
    });
    expect(getStatusSpy).toHaveBeenCalledTimes(1);

    // Volver visible la pestaña -> dispara refresco inmediato
    hiddenValue = false;
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'));
      await Promise.resolve();
    });
    expect(getStatusSpy).toHaveBeenCalledTimes(2);
    expect(vi.getTimerCount()).toBe(1);

    unmount();
  });

  it('mantiene referencia estable de refreshNow y reporta networkError sin caer en cancelaciones', async () => {
    const getStatusSpy = vi
      .spyOn(automlService, 'getStatus')
      .mockRejectedValueOnce(new Error('Network Error'))
      .mockResolvedValueOnce({ status: 'idle', eda: null, automl: null, logs: [] });

    const { result, rerender, unmount } = renderHook(({ h }) => useAutoMLPolling(h), {
      initialProps: { h: 30 },
    });
    const firstRefresh = result.current.refreshNow;

    await act(async () => {
      await Promise.resolve();
    });

    expect(result.current.networkError).toBeTruthy();

    rerender({ h: 30 });
    expect(result.current.refreshNow).toBe(firstRefresh);

    await act(async () => {
      result.current.refreshNow();
      await Promise.resolve();
    });

    expect(getStatusSpy).toHaveBeenCalledTimes(2);
    expect(result.current.networkError).toBeNull();

    unmount();
  });
});

describe('FE-03: Contratos de errores UI, estados de carga independientes y propagación de horizon', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('muestra banner de error visible en UI cuando POST /api/automl/start retorna HTTP 500', async () => {
    vi.spyOn(apiClient, 'get').mockResolvedValue({
      data: { status: 'idle', eda: null, automl: null, logs: [] },
    });
    vi.spyOn(apiClient, 'post').mockRejectedValue({
      response: { status: 500, data: { detail: 'Error interno al iniciar el torneo' } },
    });

    render(<App />);

    const startBtn = await screen.findByRole('button', { name: /Iniciar Torneo de Pronósticos/i });
    fireEvent.click(startBtn);

    await waitFor(() => {
      expect(screen.getByText(/Error interno al iniciar el torneo/i)).toBeTruthy();
    });
  });

  it('muestra indicador no intrusivo en UI cuando falla el polling (networkError)', async () => {
    vi.spyOn(apiClient, 'get').mockRejectedValue(new Error('ECONNREFUSED'));

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Error de conexión/i)).toBeTruthy();
    });
  });

  it('desdobla los estados de carga sin mostrar "Procesando..." en el botón manual durante /start y propaga horizon=180 en ingesta', async () => {
    vi.spyOn(apiClient, 'get').mockResolvedValue({
      data: { status: 'idle', eda: null, automl: null, logs: [] },
    });

    const startDeferred = createDeferred();
    const postSpy = vi.spyOn(apiClient, 'post').mockImplementation((url) => {
      if (url === '/automl/start') {
        return startDeferred.promise;
      }
      return Promise.resolve({ data: { message: 'Ingesta aplicada correctamente', started: true } });
    });

    render(<App />);

    // Seleccionar horizonte 180 días
    const select = screen.getByRole('combobox');
    fireEvent.change(select, { target: { value: '180' } });

    // Iniciar torneo y verificar que el botón manual NO dice "Procesando..."
    const startBtn = screen.getByRole('button', { name: /Iniciar Torneo de Pronósticos/i });
    fireEvent.click(startBtn);

    await waitFor(() => {
      expect(startBtn.disabled).toBe(true);
    });
    const manualBtn = screen.getByRole('button', { name: /Agregar & Reentrenar/i });
    expect(manualBtn.disabled).toBe(true);
    expect(manualBtn.textContent).toBe('Agregar & Reentrenar');

    // Resolver inicio de torneo
    await act(async () => {
      startDeferred.resolve({ data: { message: 'Torneo iniciado', started: true } });
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(manualBtn.disabled).toBe(false);
    });

    // Probar los 4 endpoints de ingesta propagando horizon=180
    fireEvent.change(screen.getByLabelText(/Fecha:/i), { target: { value: '2026-03-01' } });
    fireEvent.change(screen.getByLabelText(/Tasa TAB UF 360/i), { target: { value: '3.125' } });
    fireEvent.click(manualBtn);

    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledWith(
        '/data/append-manual',
        { fecha: '01-03-2026', tasa_tab: 3.125 },
        { params: { horizon: 180 } }
      );
    });

    const fileInput = document.querySelector('#fileInput');
    const csvFile = new File(['Fecha,Tasa_TAB\n2026-03-01,3.12\n'], 'datos.csv', { type: 'text/csv' });
    fireEvent.change(fileInput, { target: { files: [csvFile] } });

    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledWith(
        '/data/upload-file',
        expect.any(FormData),
        expect.objectContaining({
          params: { horizon: 180 },
          timeout: 60000,
        })
      );
    });

    fireEvent.click(screen.getByRole('button', { name: /Escanear Descargas/i }));
    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledWith('/data/import-cbf-excel', null, {
        params: { horizon: 180 },
      });
    });

    fireEvent.click(screen.getByRole('button', { name: /Sincronizar Directo desde Web CBF/i }));
    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledWith('/data/sync-cbf-web', null, {
        params: { horizon: 180 },
        timeout: 60000,
      });
    });
  });
});

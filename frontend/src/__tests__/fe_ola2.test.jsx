import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import apiClient from '../services/apiClient';
import ErrorBoundary from '../components/ErrorBoundary';
import { normalizeStatusPayload, formatMetric, reconcileActiveModels } from '../utils/normalizers';
import { MODEL_COLORS, getModelColor } from '../constants/models';
import App from '../App';

const __dirname = dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = resolve(__dirname, '../..');
const ROOT_DIR = resolve(FRONTEND_DIR, '..');

// Mock liviano de Recharts para entorno JSDOM
vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => <div data-testid="recharts-container">{children}</div>,
  LineChart: ({ children }) => <div data-testid="line-chart">{children}</div>,
  Line: ({ dataKey }) => <div data-testid={`line-${dataKey}`} />,
  XAxis: () => null,
  YAxis: () => null,
  CartesianGrid: () => null,
  Tooltip: () => null,
  Legend: () => null,
}));

describe('FE-04: ErrorBoundary en español, normalizeStatusPayload y formatMetric', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('captura excepciones de renderizado, muestra mensaje en español y permite reintentar', () => {
    const consoleSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    let shouldThrow = true;

    function ThrowingComponent() {
      if (shouldThrow) {
        throw new Error('Fallo simulado de renderizado');
      }
      return <div>Vista recuperada correctamente</div>;
    }

    render(
      <ErrorBoundary>
        <ThrowingComponent />
      </ErrorBoundary>
    );

    expect(screen.getByRole('alert')).toBeTruthy();
    expect(screen.getByText(/Ha ocurrido un error inesperado en la interfaz/i)).toBeTruthy();

    const retryBtn = screen.getByRole('button', { name: /Reintentar \/ Recargar vista/i });
    shouldThrow = false;
    fireEvent.click(retryBtn);

    expect(screen.getByText(/Vista recuperada correctamente/i)).toBeTruthy();
    consoleSpy.mockRestore();
  });

  it('formatea métricas numéricas finitas y retorna "—" ante null, undefined, NaN o Infinity', () => {
    expect(formatMetric(3.14159)).toBe('3.1416');
    expect(formatMetric(0.53789, 2)).toBe('0.54');
    expect(formatMetric(0, 4)).toBe('0.0000');
    expect(formatMetric(null)).toBe('—');
    expect(formatMetric(undefined)).toBe('—');
    expect(formatMetric(Number.NaN)).toBe('—');
    expect(formatMetric(Number.POSITIVE_INFINITY)).toBe('—');
    expect(formatMetric('3.14')).toBe('—');
  });

  it('normaliza payloads nulos o parciales preservando campos futuros y XAI sin lanzar excepciones', () => {
    expect(normalizeStatusPayload(null)).toEqual({
      status: 'idle',
      eda: null,
      automl: null,
      logs: [],
      cache_signature: null,
      exogenous_degraded: false,
      active_horizon: null,
    });

    const partial = normalizeStatusPayload({
      status: undefined,
      exogenous_degraded: 1,
      active_horizon: 90,
      cache_signature: 'abc_90',
      eda: {
        p_value: null,
        is_stationary: false,
        exogenous_correlation: { TPM: 0.85, IPC: null },
      },
      automl: {
        winner: 'ARIMA',
        winner_xai: { params: { order: [1, 1, 0] }, feature_importances: { TPM: 0.6 } },
        scoreboard: [{ model: 'ARIMA', mae: null, rmse: undefined }],
        test_dates: [],
        future_dates: ['2026-04-01', '2026-04-02'],
        future_forecast: [3.11, 3.12],
        future_upper: [3.2, 3.22],
        future_lower: [3.0, 3.01],
      },
      logs: null,
    });

    expect(partial.status).toBe('idle');
    expect(partial.logs).toEqual([]);
    expect(partial.exogenous_degraded).toBe(true);
    expect(partial.active_horizon).toBe(90);
    expect(partial.cache_signature).toBe('abc_90');
    expect(partial.automl.scoreboard).toHaveLength(1);
    expect(partial.automl.test_dates).toEqual([]);
    expect(partial.automl.actual_values).toEqual([]);
    expect(partial.automl.forecast_values).toEqual([]);
    expect(partial.automl.future_dates).toEqual(['2026-04-01', '2026-04-02']);
    expect(partial.automl.future_forecast).toEqual([3.11, 3.12]);
    expect(partial.automl.winner_xai).toEqual({
      params: { order: [1, 1, 0] },
      feature_importances: { TPM: 0.6 },
    });
  });

  it('renderiza App sin errores con payload parcial (p_value null, mae null, rmse undefined, test_dates vacío, status undefined)', async () => {
    vi.spyOn(apiClient, 'get').mockResolvedValue({
      data: {
        status: undefined,
        eda: { p_value: null, is_stationary: true, exogenous_correlation: { TPM: null } },
        automl: {
          winner: 'ARIMA',
          scoreboard: [{ model: 'ARIMA', mae: null, rmse: undefined }],
          test_dates: [],
        },
        logs: null,
      },
    });

    render(<App />);

    expect(await screen.findByText(/Estado:\s*IDLE/i)).toBeTruthy();
    expect(screen.getAllByText(/ARIMA/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(3);
  });
});

describe('FE-05: Constantes de modelos, getModelColor, modularización y reconciliación de activeModels', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('incluye los 11 modelos más Naive (Benchmark), aliases históricos y paleta fallback sin colisiones', () => {
    expect(Object.keys(MODEL_COLORS)).toHaveLength(12);
    expect(MODEL_COLORS['Naive (Benchmark)']).toBe('#eab308');
    expect(getModelColor('LightGBM (Optuna)')).toBe('#22c55e');
    expect(getModelColor('NBEATS')).toBe('#06b6d4');
    expect(getModelColor('HOLT_WINTERS')).toBe('#f59e0b');
    expect(getModelColor('LIGHTGBM')).toBe('#22c55e');
    expect(getModelColor('XGBOOST')).toBe('#c084fc');
    expect(getModelColor('CATBOOST')).toBe('#38bdf8');
    expect(getModelColor('ELASTICNET')).toBe('#a855f7');
    expect(getModelColor('THETA')).toBe('#d946ef');
    expect(getModelColor('LSTM_KERAS')).toBe('#f43f5e');
    expect(getModelColor('LSTM_TORCH')).toBe('#6366f1');

    const c0 = getModelColor('ModeloNuevoA', 0);
    const c1 = getModelColor('ModeloNuevoB', 1);
    const c2 = getModelColor('ModeloNuevoC', 2);
    expect(c0).toMatch(/^#[0-9a-f]{6}$/i);
    expect(new Set([c0, c1, c2]).size).toBe(3);
  });

  it('reconcileActiveModels elimina modelos huérfanos y al ganador actual', () => {
    const prev = {
      'Prophet': true,
      'ARIMA': true,
      'ModeloObsoleto': true,
      'Holt-Winters': false,
    };
    const scoreboard = [
      { model: 'ARIMA', mae: 0.04, rmse: 0.05 },
      { model: 'Prophet', mae: 0.05, rmse: 0.06 },
    ];

    expect(reconcileActiveModels(prev, scoreboard, 'ARIMA')).toEqual({
      Prophet: true,
    });
  });

  it('reconcilia checkboxes activos cuando cambia el horizonte o el modelo ganador en App', async () => {
    vi.spyOn(apiClient, 'get').mockImplementation((_url, config) => {
      const h = config?.params?.horizon;
      if (h === 90) {
        return Promise.resolve({
          data: {
            status: 'completed',
            active_horizon: 90,
            eda: { p_value: 0.2, is_stationary: true },
            automl: {
              winner: 'Prophet',
              scoreboard: [
                { model: 'Prophet', mae: 0.04, rmse: 0.05 },
                { model: 'ARIMA', mae: 0.06, rmse: 0.07 },
              ],
              test_dates: ['2026-01-01'],
              actual_values: [3.1],
              forecast_values: [3.12],
              confidence_upper: [3.2],
              confidence_lower: [3.0],
              all_forecasts: { Prophet: [3.12], ARIMA: [3.14] },
            },
            logs: [],
          },
        });
      }
      return Promise.resolve({
        data: {
          status: 'completed',
          active_horizon: 30,
          eda: { p_value: 0.2, is_stationary: true },
          automl: {
            winner: 'ARIMA',
            scoreboard: [
              { model: 'ARIMA', mae: 0.04, rmse: 0.05 },
              { model: 'Prophet', mae: 0.06, rmse: 0.07 },
            ],
            test_dates: ['2026-01-01'],
            actual_values: [3.1],
            forecast_values: [3.1],
            confidence_upper: [3.2],
            confidence_lower: [3.0],
            all_forecasts: { ARIMA: [3.1], Prophet: [3.15] },
          },
          logs: [],
        },
      });
    });

    render(<App />);

    const prophetCheckbox = await screen.findByLabelText(/Mostrar proyección de Prophet/i);
    fireEvent.click(prophetCheckbox);
    expect(prophetCheckbox.checked).toBe(true);
    expect(screen.getByTestId('line-Prophet')).toBeTruthy();

    const select = screen.getByRole('combobox');
    fireEvent.change(select, { target: { value: '90' } });

    await waitFor(() => {
      const arimaCheckbox = screen.getByLabelText(/Mostrar proyección de ARIMA/i);
      expect(arimaCheckbox.checked).toBe(false);
    });
    expect(screen.queryByTestId('line-ARIMA')).toBeNull();
  });

  it('App.jsx tiene < 150 líneas, 0 imports de axios y sin variable muerta selectedFile', () => {
    const appSource = readFileSync(resolve(FRONTEND_DIR, 'src/App.jsx'), 'utf8');
    expect(appSource.split(/\r?\n/).length).toBeLessThan(150);
    expect(appSource).not.toMatch(/from\s+['"]axios['"]/);
    expect(appSource).not.toMatch(/selectedFile/);
  });
});

describe('FE-07: Limpieza de index.css y cero estilos inline estáticos en JSX', () => {
  it('index.css no contiene reglas residuales de plantilla Vite (#root 1126px, text-align center, .counter)', () => {
    const indexCss = readFileSync(resolve(FRONTEND_DIR, 'src/index.css'), 'utf8');
    expect(indexCss).not.toMatch(/1126px/);
    expect(indexCss).not.toMatch(/text-align:\s*center/);
    expect(indexCss).not.toMatch(/\.counter/);
    expect(indexCss).not.toMatch(/#social/);
  });

  it('App.jsx y los componentes extraídos tienen 0 atributos style inline en JSX', () => {
    const jsxFiles = [
      'src/App.jsx',
      'src/components/ErrorBoundary.jsx',
      'src/components/HeaderControls.jsx',
      'src/components/ForecastChart.jsx',
      'src/components/IngestPanel.jsx',
      'src/components/EdaPanel.jsx',
      'src/components/LeaderboardPanel.jsx',
      'src/components/LiveTerminal.jsx',
    ];
    const inlineStylePattern = new RegExp('style=\\{\\{');

    for (const relPath of jsxFiles) {
      const content = readFileSync(resolve(FRONTEND_DIR, relPath), 'utf8');
      expect(content, `Archivo ${relPath} contiene estilos inline`).not.toMatch(inlineStylePattern);
    }
  });
});

describe('FE-06: Validación estática de Dockerfile.frontend, nginx.conf y docker-compose.yml', () => {
  it('Dockerfile.frontend usa node:22-alpine, npm ci, ARG VITE_API_URL=/api y nginx.conf endurecido', () => {
    const dockerfile = readFileSync(resolve(ROOT_DIR, 'Dockerfile.frontend'), 'utf8');
    expect(dockerfile).toMatch(/FROM\s+node:22-alpine\s+AS\s+build/i);
    expect(dockerfile).toMatch(/RUN\s+npm\s+ci/);
    expect(dockerfile).toMatch(/ARG\s+VITE_API_URL=\/api/);
    expect(dockerfile).toMatch(/COPY\s+frontend\/nginx\.conf\s+\/etc\/nginx\/conf\.d\/default\.conf/);
  });

  it('frontend/nginx.conf incluye gzip, try_files, proxy /api/, límite 20m y cabeceras de seguridad', () => {
    const nginxConf = readFileSync(resolve(FRONTEND_DIR, 'nginx.conf'), 'utf8');
    expect(nginxConf).toMatch(/gzip\s+on;/);
    expect(nginxConf).toMatch(/try_files\s+\$uri\s+\$uri\/\s+\/index\.html;/);
    expect(nginxConf).toMatch(/proxy_pass\s+http:\/\/backend:8000\/api\/;/);
    expect(nginxConf).toMatch(/client_max_body_size\s+20m;/);
    expect(nginxConf).toMatch(/X-Content-Type-Options\s+"nosniff"/);
    expect(nginxConf).toMatch(/X-Frame-Options\s+"DENY"/);
    expect(nginxConf).toMatch(/Referrer-Policy\s+"strict-origin-when-cross-origin"/);
  });

  it('docker-compose.yml omite version obsoleto, define VITE_API_URL y healthcheck', () => {
    const compose = readFileSync(resolve(ROOT_DIR, 'docker-compose.yml'), 'utf8');
    expect(compose).not.toMatch(/^\s*version:/m);
    expect(compose).toMatch(/VITE_API_URL:\s*\/api/);
    expect(compose).toMatch(/healthcheck:/);
  });
});

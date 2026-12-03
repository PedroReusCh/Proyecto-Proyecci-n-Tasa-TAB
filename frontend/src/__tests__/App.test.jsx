import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import apiClient from '../services/apiClient';
import ForecastChart from '../components/ForecastChart';
import LiveTerminal from '../components/LiveTerminal';
import LeaderboardPanel from '../components/LeaderboardPanel';
import App from '../App';

const __dirname = dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = resolve(__dirname, '../..');

const capturedChartCalls = [];
const capturedAreaProps = [];
const capturedLineProps = [];

vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => <div data-testid="recharts-container">{children}</div>,
  ComposedChart: ({ data, children }) => {
    capturedChartCalls.push(data);
    return <div data-testid="composed-chart">{children}</div>;
  },
  Area: (props) => {
    capturedAreaProps.push(props);
    return <div data-testid={`area-${props.dataKey}`} />;
  },
  Line: (props) => {
    capturedLineProps.push(props);
    return <div data-testid={`line-${props.dataKey}`} />;
  },
  XAxis: () => null,
  YAxis: () => null,
  CartesianGrid: () => null,
  Tooltip: () => null,
  Legend: () => null,
}));

function buildSampleStatus() {
  return {
    status: 'completed',
    cache_signature: 'sig_sample_30',
    active_horizon: 30,
    exogenous_degraded: false,
    eda: {
      p_value: 0.045,
      is_stationary: true,
      exogenous_correlation: { TPM: 0.85, IPC: -0.15 },
    },
    automl: {
      winner: 'LightGBM (Optuna)',
      scoreboard: [
        { model: 'LightGBM (Optuna)', mae: 0.04, rmse: 0.05 },
        { model: 'ARIMA', mae: 0.06, rmse: 0.08 },
      ],
      test_dates: ['2026-02-01', '2026-02-02'],
      actual_values: [3.1, 3.12],
      forecast_values: [3.09, 3.11],
      confidence_lower: [3.0, 3.02],
      confidence_upper: [3.18, 3.2],
      all_forecasts: {
        'LightGBM (Optuna)': [3.09, 3.11],
        ARIMA: [3.14, 3.16],
      },
      future_dates: ['2026-02-03', '2026-02-04'],
      future_forecast: [3.13, 3.15],
      future_lower: [3.03, 3.04],
      future_upper: [3.23, 3.26],
    },
    logs: ['[10:00:00] Torneo finalizado'],
  };
}

describe('FE-08: Optimización de ForecastChart, LeaderboardPanel y LiveTerminal', () => {
  beforeEach(() => {
    capturedChartCalls.length = 0;
    capturedAreaProps.length = 0;
    capturedLineProps.length = 0;
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('usa ComposedChart + Area [lower, upper] con isAnimationActive=false, excluye ganador de all_forecasts y empalma test_dates + future_dates', () => {
    const sample = buildSampleStatus();

    render(
      <ForecastChart
        automl={sample.automl}
        activeModels={{ 'LightGBM (Optuna)': true, ARIMA: true }}
      />
    );

    expect(screen.getByTestId('composed-chart')).toBeTruthy();
    expect(screen.getByTestId('area-confidenceRange')).toBeTruthy();
    expect(capturedAreaProps[0].isAnimationActive).toBe(false);

    // Excluye al ganador del bucle comparativo de all_forecasts (no hay line-LightGBM (Optuna))
    expect(screen.queryByTestId('line-LightGBM (Optuna)')).toBeNull();
    expect(screen.getByTestId('line-Prediccion')).toBeTruthy();
    expect(screen.getByTestId('line-ARIMA')).toBeTruthy();

    // Todas las líneas desactivan animaciones en actualizaciones en vivo
    for (const lp of capturedLineProps) {
      expect(lp.isAnimationActive).toBe(false);
    }

    // Empalma test_dates + future_dates en el eje X
    const chartData = capturedChartCalls[0];
    expect(chartData).toHaveLength(4);
    expect(chartData.map((r) => r.date)).toEqual([
      '2026-02-01',
      '2026-02-02',
      '2026-02-03',
      '2026-02-04',
    ]);
    expect(chartData[0].confidenceRange).toEqual([3.0, 3.18]);
    expect(chartData[2].Real).toBeNull();
    expect(chartData[2].Prediccion).toBe(3.13);
    expect(chartData[2].confidenceRange).toEqual([3.03, 3.23]);
    expect(chartData[3].Prediccion).toBe(3.15);
    expect(chartData[3].confidenceRange).toEqual([3.04, 3.26]);
    expect(chartData[0]['LightGBM (Optuna)']).toBeUndefined();
  });

  it('mantiene memoizada la referencia de chartData al editar inputs de ingesta en App', async () => {
    vi.spyOn(apiClient, 'get').mockResolvedValue({ data: buildSampleStatus() });

    render(<App />);

    await screen.findByTestId('composed-chart');
    const initialChartData = capturedChartCalls.at(-1);

    const fechaInput = screen.getByLabelText(/Fecha:/i);
    const tasaInput = screen.getByLabelText(/Tasa TAB UF 360/i);
    fireEvent.change(fechaInput, { target: { value: '2026-03-01' } });
    fireEvent.change(tasaInput, { target: { value: '3.25' } });

    expect(capturedChartCalls.at(-1)).toBe(initialChartData);
  });

  it('marca checkbox del ganador como checked y disabled en LeaderboardPanel con aria-label accesible', () => {
    const onToggleModel = vi.fn();
    render(
      <LeaderboardPanel
        automl={{
          winner: 'LightGBM (Optuna)',
          scoreboard: [
            { model: 'LightGBM (Optuna)', mae: 0.04, rmse: 0.05 },
            { model: 'ARIMA', mae: 0.06, rmse: 0.08 },
          ],
        }}
        activeModels={{}}
        onToggleModel={onToggleModel}
      />
    );

    const winnerCheckbox = screen.getByLabelText(/Mostrar proyección de LightGBM \(Optuna\)/i);
    const arimaCheckbox = screen.getByLabelText(/Mostrar proyección de ARIMA/i);

    expect(winnerCheckbox.checked).toBe(true);
    expect(winnerCheckbox.disabled).toBe(true);
    expect(arimaCheckbox.checked).toBe(false);
    expect(arimaCheckbox.disabled).toBe(false);
  });

  it('LiveTerminal solo hace auto-scroll si crecen logs o cambia logs.at(-1) y el usuario está a <= 24px del fondo', () => {
    const { rerender } = render(<LiveTerminal logs={['Línea 1', 'Línea 2']} />);
    const logContainer = screen.getByRole('log');
    expect(logContainer).toHaveAttribute('aria-live', 'polite');

    let scrollHeightVal = 500;
    let scrollTopVal = 320;
    Object.defineProperty(logContainer, 'clientHeight', { configurable: true, value: 180 });
    Object.defineProperty(logContainer, 'scrollHeight', {
      configurable: true,
      get: () => scrollHeightVal,
    });
    Object.defineProperty(logContainer, 'scrollTop', {
      configurable: true,
      get: () => scrollTopVal,
      set: (v) => {
        scrollTopVal = v;
      },
    });

    // Usuario cerca del fondo (500 - 320 - 180 = 0 <= 24) y llega nuevo log
    fireEvent.scroll(logContainer);
    scrollHeightVal = 540;
    rerender(<LiveTerminal logs={['Línea 1', 'Línea 2', 'Línea 3']} />);
    expect(scrollTopVal).toBe(540);

    // Usuario scrollea arriba lejos del fondo (540 - 100 - 180 = 260 > 24)
    scrollTopVal = 100;
    fireEvent.scroll(logContainer);
    scrollHeightVal = 580;
    rerender(<LiveTerminal logs={['Línea 1', 'Línea 2', 'Línea 3', 'Línea 4']} />);
    expect(scrollTopVal).toBe(100);

    // Usuario vuelve a estar a 20px del fondo (<= 24px) y cambia logs.at(-1) con igual longitud
    scrollTopVal = 380; // 580 - 380 - 180 = 20 <= 24
    fireEvent.scroll(logContainer);
    scrollHeightVal = 600;
    rerender(<LiveTerminal logs={['Línea 2', 'Línea 3', 'Línea 4', 'Línea 5']} />);
    expect(scrollTopVal).toBe(600);

    // Nueva referencia de array con igual longitud e igual último log no fuerza scrollTop
    scrollTopVal = 250;
    rerender(<LiveTerminal logs={['Línea 2', 'Línea 3', 'Línea 4', 'Línea 5']} />);
    expect(scrollTopVal).toBe(250);
  });
});

describe('FE-09: Accesibilidad HTML, CSS WCAG AA, focus-visible y ausencia de anti-patrones', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('index.html declara lang="es" y título oficial en español', () => {
    const html = readFileSync(resolve(FRONTEND_DIR, 'index.html'), 'utf8');
    expect(html).toMatch(/<html\s+lang="es">/i);
    expect(html).toMatch(/<title>Tasa TAB - Motor AutoML v3\.0<\/title>/);
  });

  it('asocia label htmlFor="selectHorizon" con el selector de horizonte en HeaderControls', async () => {
    vi.spyOn(apiClient, 'get').mockResolvedValue({
      data: { status: 'idle', eda: null, automl: null, logs: [] },
    });

    render(<App />);
    const select = await screen.findByLabelText(/Proyección:/i);
    expect(select).toHaveAttribute('id', 'selectHorizon');
  });

  it('App.css usa --text-muted #94a3b8 (>= 4.5:1 WCAG AA) y define :focus-visible', () => {
    const css = readFileSync(resolve(FRONTEND_DIR, 'src/App.css'), 'utf8');
    expect(css).toMatch(/--text-muted:\s*#94a3b8/i);
    expect(css).toMatch(/:focus-visible/);
    expect(css).not.toMatch(/#64748b/i);
  });

  it('src/ no contiene localhost:8000, document.getElementById ni directivas eslint-disable', () => {
    const srcFiles = [
      'src/App.jsx',
      'src/hooks/useAutoMLPolling.js',
      'src/utils/validators.js',
      'src/utils/normalizers.js',
      'src/services/apiClient.js',
      'src/services/automlService.js',
      'src/components/HeaderControls.jsx',
      'src/components/ForecastChart.jsx',
      'src/components/IngestPanel.jsx',
      'src/components/EdaPanel.jsx',
      'src/components/LeaderboardPanel.jsx',
      'src/components/LiveTerminal.jsx',
      'src/components/ErrorBoundary.jsx',
    ];

    for (const rel of srcFiles) {
      const content = readFileSync(resolve(FRONTEND_DIR, rel), 'utf8');
      expect(content, `${rel} contiene localhost:8000`).not.toMatch(/localhost:8000/);
      expect(content, `${rel} contiene document.getElementById`).not.toMatch(/document\.getElementById/);
      expect(content, `${rel} contiene eslint-disable`).not.toMatch(/eslint-disable/);
    }

    const appSource = readFileSync(resolve(FRONTEND_DIR, 'src/App.jsx'), 'utf8');
    expect(appSource.split(/\r?\n/).length).toBeLessThan(150);
  });
});

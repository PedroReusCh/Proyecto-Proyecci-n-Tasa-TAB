const VALID_STATUSES = new Set(['idle', 'running', 'completed', 'error']);

const DEFAULT_STATUS_PAYLOAD = {
  status: 'idle',
  eda: null,
  automl: null,
  logs: [],
  cache_signature: null,
  exogenous_degraded: false,
  active_horizon: null,
};

function toFiniteOrNull(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function alignSeriesLength(series, targetLength) {
  const source = Array.isArray(series) ? series : [];
  const aligned = new Array(targetLength);
  for (let i = 0; i < targetLength; i++) {
    const val = source[i];
    if (typeof val === 'number') {
      aligned[i] = Number.isFinite(val) ? val : null;
    } else {
      aligned[i] = val ?? null;
    }
  }
  return aligned;
}

/**
 * Formatea una métrica numérica finita con decimales fijos o retorna '—'.
 */
export function formatMetric(value, decimals = 4) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }
  return value.toFixed(decimals);
}

/**
 * Normaliza la respuesta de /api/automl/status garantizando estructuras seguras
 * ante campos nulos, parciales o indefinidos.
 */
export function normalizeStatusPayload(raw) {
  if (!raw || typeof raw !== 'object') {
    return { ...DEFAULT_STATUS_PAYLOAD };
  }

  const status = VALID_STATUSES.has(raw.status) ? raw.status : 'idle';
  const logs = Array.isArray(raw.logs) ? raw.logs.map((item) => String(item ?? '')) : [];

  let eda = null;
  if (raw.eda && typeof raw.eda === 'object' && !Array.isArray(raw.eda)) {
    const rawCorr = raw.eda.exogenous_correlation;
    eda = {
      ...raw.eda,
      ADF_Statistic: toFiniteOrNull(raw.eda.ADF_Statistic),
      p_value: toFiniteOrNull(raw.eda.p_value),
      is_stationary: Boolean(raw.eda.is_stationary),
      kpss_statistic: toFiniteOrNull(raw.eda.kpss_statistic),
      kpss_p_value: toFiniteOrNull(raw.eda.kpss_p_value),
      recommended_d: toFiniteOrNull(raw.eda.recommended_d),
      recommended_lags: Array.isArray(raw.eda.recommended_lags) ? raw.eda.recommended_lags : [],
      exogenous_correlation:
        rawCorr && typeof rawCorr === 'object' && !Array.isArray(rawCorr) ? rawCorr : null,
    };
  }

  let automl = null;
  if (raw.automl && typeof raw.automl === 'object' && !Array.isArray(raw.automl)) {
    const testDates = Array.isArray(raw.automl.test_dates) ? raw.automl.test_dates : [];
    const backtestLen = testDates.length;

    const futureDates = Array.isArray(raw.automl.future_dates) ? raw.automl.future_dates : [];
    const futureLen = futureDates.length;

    const rawAllForecasts =
      raw.automl.all_forecasts &&
      typeof raw.automl.all_forecasts === 'object' &&
      !Array.isArray(raw.automl.all_forecasts)
        ? raw.automl.all_forecasts
        : {};

    const normalizedAllForecasts = {};
    for (const [modelName, series] of Object.entries(rawAllForecasts)) {
      normalizedAllForecasts[modelName] = alignSeriesLength(series, backtestLen);
    }

    const rawScoreboard = Array.isArray(raw.automl.scoreboard) ? raw.automl.scoreboard : [];
    const scoreboard = rawScoreboard
      .filter((entry) => entry && typeof entry === 'object')
      .map((entry) => ({
        ...entry,
        model:
          typeof entry.model === 'string' && entry.model.trim().length > 0
            ? entry.model
            : 'Modelo Desconocido',
      }));

    automl = {
      ...raw.automl,
      winner: typeof raw.automl.winner === 'string' ? raw.automl.winner : '',
      winner_metrics:
        raw.automl.winner_metrics &&
        typeof raw.automl.winner_metrics === 'object' &&
        !Array.isArray(raw.automl.winner_metrics)
          ? raw.automl.winner_metrics
          : null,
      winner_xai:
        raw.automl.winner_xai &&
        typeof raw.automl.winner_xai === 'object' &&
        !Array.isArray(raw.automl.winner_xai)
          ? raw.automl.winner_xai
          : null,
      cv_folds: toFiniteOrNull(raw.automl.cv_folds),
      scoreboard,
      test_dates: testDates,
      actual_values: alignSeriesLength(raw.automl.actual_values, backtestLen),
      forecast_values: alignSeriesLength(raw.automl.forecast_values, backtestLen),
      confidence_upper: alignSeriesLength(raw.automl.confidence_upper, backtestLen),
      confidence_lower: alignSeriesLength(raw.automl.confidence_lower, backtestLen),
      all_forecasts: normalizedAllForecasts,
      future_dates: futureDates,
      future_forecast: alignSeriesLength(raw.automl.future_forecast, futureLen),
      future_upper: alignSeriesLength(raw.automl.future_upper, futureLen),
      future_lower: alignSeriesLength(raw.automl.future_lower, futureLen),
    };
  }

  return {
    status,
    eda,
    automl,
    logs,
    cache_signature: typeof raw.cache_signature === 'string' ? raw.cache_signature : null,
    exogenous_degraded: Boolean(raw.exogenous_degraded),
    active_horizon: toFiniteOrNull(raw.active_horizon),
  };
}

/**
 * Reconcilia las curvas comparativas activas respecto al scoreboard y ganador actuales,
 * descartando claves huérfanas o la curva del modelo ganador.
 */
export function reconcileActiveModels(prevActiveModels, scoreboard, winner) {
  if (!prevActiveModels || typeof prevActiveModels !== 'object' || !Array.isArray(scoreboard)) {
    return {};
  }

  const validComparables = new Set(
    scoreboard
      .map((entry) => entry?.model)
      .filter((modelName) => typeof modelName === 'string' && modelName.length > 0 && modelName !== winner)
  );

  const next = {};
  for (const [modelName, isActive] of Object.entries(prevActiveModels)) {
    if (isActive && validComparables.has(modelName)) {
      next[modelName] = true;
    }
  }
  return next;
}

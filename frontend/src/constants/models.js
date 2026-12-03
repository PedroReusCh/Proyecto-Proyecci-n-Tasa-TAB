/**
 * Mapa canónico de colores por modelo (11 algoritmos AutoML + Naive Benchmark).
 */
export const MODEL_COLORS = {
  'ARIMA': '#ec4899',
  'Prophet': '#10b981',
  'Holt-Winters': '#f59e0b',
  'Theta Method': '#d946ef',
  'XGBoost (Optuna)': '#c084fc',
  'LightGBM (Optuna)': '#22c55e',
  'CatBoost (Optuna)': '#38bdf8',
  'ElasticNet (Optuna)': '#a855f7',
  'N-BEATS (NeuralForecast)': '#06b6d4',
  'LSTM (Keras)': '#f43f5e',
  'LSTM (PyTorch)': '#6366f1',
  'Naive (Benchmark)': '#eab308',
};

const NORMALIZED_MODEL_COLORS = {
  ...Object.fromEntries(
    Object.entries(MODEL_COLORS).map(([name, color]) => [name.toUpperCase(), color])
  ),
  'NBEATS': '#06b6d4',
  'N-BEATS': '#06b6d4',
  'HOLT_WINTERS': '#f59e0b',
  'LIGHTGBM': '#22c55e',
  'XGBOOST': '#c084fc',
  'CATBOOST': '#38bdf8',
  'ELASTICNET': '#a855f7',
  'THETA': '#d946ef',
  'LSTM_KERAS': '#f43f5e',
  'LSTM_TORCH': '#6366f1',
  'NAIVE': '#eab308',
  'NAIVE_PERSISTENCE': '#eab308',
};

const FALLBACK_PALETTE = [
  '#14b8a6',
  '#f97316',
  '#84cc16',
  '#0ea5e9',
  '#e11d48',
  '#8b5cf6',
  '#facc15',
  '#2dd4bf',
];

function hashModelName(name) {
  let hash = 0;
  for (let i = 0; i < name.length; i++) {
    hash = (hash * 31 + name.charCodeAt(i)) >>> 0;
  }
  return hash;
}

/**
 * Retorna el color hexadecimal asociado a un modelo, soportando aliases históricos
 * y una paleta fallback determinista sin colisiones para nombres nuevos.
 */
export function getModelColor(modelName, index) {
  const normalized = typeof modelName === 'string' ? modelName.trim().toUpperCase() : '';
  if (normalized && NORMALIZED_MODEL_COLORS[normalized]) {
    return NORMALIZED_MODEL_COLORS[normalized];
  }

  if (typeof index === 'number' && Number.isFinite(index)) {
    const safeIdx = Math.abs(Math.trunc(index)) % FALLBACK_PALETTE.length;
    return FALLBACK_PALETTE[safeIdx];
  }

  const fallbackIdx = normalized ? hashModelName(normalized) % FALLBACK_PALETTE.length : 0;
  return FALLBACK_PALETTE[fallbackIdx];
}

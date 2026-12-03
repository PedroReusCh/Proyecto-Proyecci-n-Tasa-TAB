import { useMemo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { getModelColor } from '../constants/models';

const CHART_MARGIN = { top: 20, right: 30, left: 20, bottom: 5 };
const TOOLTIP_CONTENT_STYLE = { backgroundColor: '#1e293b', border: '1px solid #334155' };
const TOOLTIP_ITEM_STYLE = { color: '#e2e8f0' };

/**
 * Visualizador principal de series temporales reales, predicción ganadora y modelos comparativos.
 */
export function ForecastChart({ automl, activeModels }) {
  const chartData = useMemo(() => {
    if (!automl || !Array.isArray(automl.test_dates) || automl.test_dates.length === 0) {
      return [];
    }

    const dates = automl.test_dates;
    const actuals = Array.isArray(automl.actual_values) ? automl.actual_values : [];
    const forecasts = Array.isArray(automl.forecast_values) ? automl.forecast_values : [];
    const confUpper = Array.isArray(automl.confidence_upper) ? automl.confidence_upper : [];
    const confLower = Array.isArray(automl.confidence_lower) ? automl.confidence_lower : [];
    const allForecasts = automl.all_forecasts && typeof automl.all_forecasts === 'object'
      ? automl.all_forecasts
      : {};

    return dates.map((date, idx) => {
      const row = {
        date,
        Real: actuals[idx] ?? null,
        Prediccion: forecasts[idx] ?? null,
        'Límite Sup (95%)': confUpper[idx] ?? null,
        'Límite Inf (95%)': confLower[idx] ?? null,
      };

      for (const modelName of Object.keys(allForecasts)) {
        row[modelName] = Array.isArray(allForecasts[modelName]) ? (allForecasts[modelName][idx] ?? null) : null;
      }

      return row;
    });
  }, [automl]);

  const scoreboard = Array.isArray(automl?.scoreboard) ? automl.scoreboard : [];

  return (
    <div className="panel chart-panel">
      <h3 className="section-title">
        Visualizador de Series Temporales {automl?.winner ? `— Ganador: ${automl.winner}` : ''}
      </h3>

      {chartData.length > 0 ? (
        <div className="chart-wrapper">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={CHART_MARGIN}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="date" stroke="#94a3b8" minTickGap={30} />
              <YAxis domain={['auto', 'auto']} stroke="#94a3b8" />
              <Tooltip
                contentStyle={TOOLTIP_CONTENT_STYLE}
                itemStyle={TOOLTIP_ITEM_STYLE}
              />
              <Legend />

              <Line
                type="monotone"
                dataKey="Real"
                stroke="#94a3b8"
                strokeWidth={2}
                dot={false}
                name="Tasa TAB Real"
              />

              <Line
                type="monotone"
                dataKey="Prediccion"
                stroke="#3b82f6"
                strokeWidth={3}
                dot={false}
                name={`Predicción (${automl?.winner || 'Ganador'})`}
              />

              <Line
                type="monotone"
                dataKey="Límite Sup (95%)"
                stroke="#3b82f6"
                strokeWidth={1}
                strokeDasharray="5 5"
                dot={false}
                legendType="none"
              />
              <Line
                type="monotone"
                dataKey="Límite Inf (95%)"
                stroke="#3b82f6"
                strokeWidth={1}
                strokeDasharray="5 5"
                dot={false}
                legendType="none"
              />

              {scoreboard.map((entry, idx) => {
                const mName = entry.model;
                if (!activeModels?.[mName] || mName === automl?.winner) {
                  return null;
                }
                return (
                  <Line
                    key={mName}
                    type="monotone"
                    dataKey={mName}
                    stroke={getModelColor(mName, idx)}
                    strokeWidth={2}
                    dot={false}
                    name={`Pred. ${mName}`}
                  />
                );
              })}
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="chart-empty">
          Inicia el torneo AutoML para visualizar los resultados analíticos
        </div>
      )}
    </div>
  );
}

export default ForecastChart;

import { useMemo } from 'react';
import * as Recharts from 'recharts';
import { getModelColor } from '../constants/models';

const {
  ResponsiveContainer,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} = Recharts;

const ChartComponent = Object.prototype.hasOwnProperty.call(Recharts, 'ComposedChart')
  ? Recharts.ComposedChart
  : Recharts.LineChart;

const AreaComponent = Object.prototype.hasOwnProperty.call(Recharts, 'Area')
  ? Recharts.Area
  : null;

const CHART_MARGIN = { top: 20, right: 30, left: 20, bottom: 5 };
const TOOLTIP_CONTENT_STYLE = { backgroundColor: '#1e293b', border: '1px solid #334155' };
const TOOLTIP_ITEM_STYLE = { color: '#e2e8f0' };

function buildConfidenceRange(lowerVal, upperVal) {
  if (
    typeof lowerVal === 'number' &&
    Number.isFinite(lowerVal) &&
    typeof upperVal === 'number' &&
    Number.isFinite(upperVal)
  ) {
    return [lowerVal, upperVal];
  }
  return null;
}

/**
 * Visualizador principal de series temporales reales, cono conformal 95% y modelos comparativos.
 */
export function ForecastChart({ automl, activeModels }) {
  const chartData = useMemo(() => {
    if (!automl) {
      return [];
    }

    const testDates = Array.isArray(automl.test_dates) ? automl.test_dates : [];
    const futureDates = Array.isArray(automl.future_dates) ? automl.future_dates : [];
    if (testDates.length === 0 && futureDates.length === 0) {
      return [];
    }

    const actuals = Array.isArray(automl.actual_values) ? automl.actual_values : [];
    const forecasts = Array.isArray(automl.forecast_values) ? automl.forecast_values : [];
    const confUpper = Array.isArray(automl.confidence_upper) ? automl.confidence_upper : [];
    const confLower = Array.isArray(automl.confidence_lower) ? automl.confidence_lower : [];
    const futureForecast = Array.isArray(automl.future_forecast) ? automl.future_forecast : [];
    const futureUpper = Array.isArray(automl.future_upper) ? automl.future_upper : [];
    const futureLower = Array.isArray(automl.future_lower) ? automl.future_lower : [];
    const allForecasts = automl.all_forecasts && typeof automl.all_forecasts === 'object'
      ? automl.all_forecasts
      : {};
    const winnerName = automl.winner || '';

    const comparativeModelNames = Object.keys(allForecasts).filter(
      (modelName) => modelName !== winnerName
    );

    const rows = testDates.map((date, idx) => {
      const lower = confLower[idx] ?? null;
      const upper = confUpper[idx] ?? null;
      const row = {
        date,
        Real: actuals[idx] ?? null,
        Prediccion: forecasts[idx] ?? null,
        confidenceRange: buildConfidenceRange(lower, upper),
        'Límite Sup (95%)': upper,
        'Límite Inf (95%)': lower,
      };

      for (const modelName of comparativeModelNames) {
        row[modelName] = Array.isArray(allForecasts[modelName])
          ? (allForecasts[modelName][idx] ?? null)
          : null;
      }

      return row;
    });

    for (let idx = 0; idx < futureDates.length; idx++) {
      const lower = futureLower[idx] ?? null;
      const upper = futureUpper[idx] ?? null;
      const row = {
        date: futureDates[idx],
        Real: null,
        Prediccion: futureForecast[idx] ?? null,
        confidenceRange: buildConfidenceRange(lower, upper),
        'Límite Sup (95%)': upper,
        'Límite Inf (95%)': lower,
      };

      for (const modelName of comparativeModelNames) {
        row[modelName] = null;
      }

      rows.push(row);
    }

    return rows;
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
            <ChartComponent data={chartData} margin={CHART_MARGIN}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="date" stroke="#94a3b8" minTickGap={30} />
              <YAxis domain={['auto', 'auto']} stroke="#94a3b8" />
              <Tooltip
                contentStyle={TOOLTIP_CONTENT_STYLE}
                itemStyle={TOOLTIP_ITEM_STYLE}
              />
              <Legend />

              {AreaComponent ? (
                <AreaComponent
                  type="monotone"
                  dataKey="confidenceRange"
                  stroke="#3b82f6"
                  strokeWidth={1}
                  strokeOpacity={0.35}
                  fill="#3b82f6"
                  fillOpacity={0.18}
                  isAnimationActive={false}
                  name="Intervalo Confianza (95%)"
                />
              ) : (
                <>
                  <Line
                    type="monotone"
                    dataKey="Límite Sup (95%)"
                    stroke="#3b82f6"
                    strokeWidth={1}
                    strokeDasharray="5 5"
                    dot={false}
                    isAnimationActive={false}
                    legendType="none"
                  />
                  <Line
                    type="monotone"
                    dataKey="Límite Inf (95%)"
                    stroke="#3b82f6"
                    strokeWidth={1}
                    strokeDasharray="5 5"
                    dot={false}
                    isAnimationActive={false}
                    legendType="none"
                  />
                </>
              )}

              <Line
                type="monotone"
                dataKey="Real"
                stroke="#94a3b8"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
                name="Tasa TAB Real"
              />

              <Line
                type="monotone"
                dataKey="Prediccion"
                stroke="#3b82f6"
                strokeWidth={3}
                dot={false}
                isAnimationActive={false}
                name={`Predicción (${automl?.winner || 'Ganador'})`}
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
                    isAnimationActive={false}
                    name={`Pred. ${mName}`}
                  />
                );
              })}
            </ChartComponent>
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

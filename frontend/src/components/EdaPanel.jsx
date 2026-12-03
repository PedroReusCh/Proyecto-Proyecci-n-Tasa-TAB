import { formatMetric } from '../utils/normalizers';

/**
 * Panel de análisis exploratorio (estacionariedad y correlaciones exógenas).
 */
export function EdaPanel({ eda }) {
  const correlations = eda?.exogenous_correlation
    ? Object.entries(eda.exogenous_correlation)
    : [];

  return (
    <div className="panel">
      <h3 className="section-title">Análisis Exploratorio (EDA)</h3>
      {eda ? (
        <div>
          <div className="metric-row">
            <span>Estabilidad (Dickey-Fuller):</span>
            <span className={eda.is_stationary ? 'text-positive' : 'text-negative'}>
              {eda.is_stationary ? '✅ Estacionaria' : '❌ No Estacionaria'}
            </span>
          </div>
          <div className="metric-row">
            <span>P-Value Ponderado:</span>
            <span>{formatMetric(eda.p_value, 4)}</span>
          </div>
          <hr className="eda-divider" />
          <p className="eda-subtitle">Impacto Exógenas (Fuerza Lineal):</p>
          {correlations.map(([key, val]) => {
            const pct = typeof val === 'number' && Number.isFinite(val) ? `${formatMetric(val * 100, 1)}%` : '—';
            return (
              <div className="metric-row" key={key}>
                <span>{key.toUpperCase()}</span>
                <span>{pct}</span>
              </div>
            );
          })}
        </div>
      ) : (
        <span className="panel-empty-text">Esperando simulación del torneo...</span>
      )}
    </div>
  );
}

export default EdaPanel;

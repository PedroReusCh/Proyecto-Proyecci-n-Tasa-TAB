import { formatMetric } from '../utils/normalizers';

/**
 * Tabla comparativa de modelos evaluados en el torneo AutoML.
 */
export function LeaderboardPanel({ automl, activeModels, onToggleModel }) {
  const scoreboard = Array.isArray(automl?.scoreboard) ? automl.scoreboard : [];

  return (
    <div className="panel">
      <h3 className="section-title">Leaderboard &amp; Comparación</h3>
      {automl && scoreboard.length > 0 ? (
        <div className="table-responsive">
          <table className="scoreboard-table">
            <thead>
              <tr>
                <th className="col-toggle">Ver</th>
                <th>Algoritmo</th>
                <th>MAE</th>
                <th>RMSE</th>
              </tr>
            </thead>
            <tbody>
              {scoreboard.map((entry, idx) => {
                const isWinner = automl.winner ? entry.model === automl.winner : idx === 0;
                const isChecked = isWinner || Boolean(activeModels?.[entry.model]);
                return (
                  <tr key={entry.model} className={isWinner ? 'scoreboard-row-winner' : undefined}>
                    <td className="cell-center">
                      <input
                        type="checkbox"
                        className="model-checkbox"
                        aria-label={`Mostrar proyección de ${entry.model}`}
                        checked={isChecked}
                        onChange={() => onToggleModel(entry.model)}
                        disabled={isWinner}
                      />
                    </td>
                    <td className={isWinner ? 'cell-winner' : undefined}>
                      {isWinner && '🏆 '}
                      {entry.model}
                    </td>
                    <td>{formatMetric(entry.mae, 4)}</td>
                    <td>{formatMetric(entry.rmse, 4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <span className="panel-empty-text">El rank se completará al evaluar los resultados.</span>
      )}
    </div>
  );
}

export default LeaderboardPanel;

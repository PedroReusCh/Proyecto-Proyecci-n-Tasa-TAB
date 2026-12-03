/**
 * Cabecera del tablero con selector de horizonte, estado del motor y botón de inicio.
 */
export function HeaderControls({
  horizon,
  onHorizonChange,
  status,
  startingTournament,
  isBusy,
  onStartTournament,
}) {
  const safeStatus = status || 'idle';

  return (
    <header>
      <div>
        <h1>Tasa TAB - Motor AutoML v3.0</h1>
        <p className="header-subtitle">
          Plataforma Predictiva de Series Financieras &amp; Optimización Bayesiana
        </p>
      </div>

      <div className="header-actions">
        <div className="horizon-selector-group">
          <label htmlFor="selectHorizon" className="horizon-label">
            Proyección:
          </label>
          <select
            id="selectHorizon"
            className="select-horizon"
            value={horizon}
            onChange={(e) => onHorizonChange(Number(e.target.value))}
            disabled={safeStatus === 'running'}
          >
            <option value={7}>7 días (Corto Plazo)</option>
            <option value={30}>30 días (Mensual)</option>
            <option value={90}>90 días (Trimestral)</option>
            <option value={180}>180 días (Semestral)</option>
            <option value={365}>365 días (1 Año)</option>
          </select>
        </div>

        <span className={`status-badge status-${safeStatus}`}>
          Estado: {safeStatus.toUpperCase()}
        </span>

        <button
          type="button"
          className="btn-primary"
          onClick={onStartTournament}
          disabled={isBusy}
        >
          {safeStatus === 'running'
            ? 'Entrenando Modelos...'
            : startingTournament
              ? 'Iniciando Torneo...'
              : 'Iniciar Torneo de Pronósticos'}
        </button>
      </div>
    </header>
  );
}

export default HeaderControls;

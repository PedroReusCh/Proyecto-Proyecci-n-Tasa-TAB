import { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';
import './App.css';

const API_URL = 'http://localhost:8000/api/automl';

const MODEL_COLORS = {
  "ARIMA": "#ec4899",
  "PROPHET": "#10b981",
  "HOLT-WINTERS": "#f59e0b",
  "THETA METHOD": "#d946ef",
  "THETA": "#d946ef",
  "XGBOOST": "#c084fc",
  "XGBOOST (OPTUNA)": "#c084fc",
  "LIGHTGBM": "#22c55e",
  "LIGHTGBM (OPTUNA)": "#22c55e",
  "CATBOOST": "#38bdf8",
  "CATBOOST (OPTUNA)": "#38bdf8",
  "ELASTICNET": "#a855f7",
  "ELASTICNET (OPTUNA)": "#a855f7",
  "N-BEATS": "#06b6d4",
  "N-BEATS (NEURALFORECAST)": "#06b6d4",
  "LSTM (KERAS)": "#f43f5e",
  "LSTM (PYTORCH)": "#6366f1",
  "LSTM_KERAS": "#f43f5e",
  "LSTM_TORCH": "#6366f1"
};

function App() {
  const [data, setData] = useState({ status: 'idle', eda: null, automl: null, logs: [] });
  const [loading, setLoading] = useState(false);
  const [horizon, setHorizon] = useState(30);
  const [activeModels, setActiveModels] = useState({});
  
  // Nuevos estados para la ingesta interactiva
  const [inputFecha, setInputFecha] = useState('');
  const [inputTasa, setInputTasa] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [ingestStatus, setIngestStatus] = useState({ type: '', message: '' });
  const [scanningDownloads, setScanningDownloads] = useState(false);
  const [syncingWeb, setSyncingWeb] = useState(false);

  const terminalContainerRef = useRef(null);

  const fetchStatus = async () => {
    try {
      const res = await axios.get(`${API_URL}/status?horizon=${horizon}`);
      setData(res.data);
      if (res.data.status === 'running') {
        setTimeout(fetchStatus, 3000); // Polling rápido si está entrenando
      }
    } catch (err) {
      console.error("Error al consultar estado:", err);
    }
  };

  useEffect(() => {
    fetchStatus();
    
    // Polling continuo de fondo cada 15s para capturar auto-actualizaciones del demonio de Descargas
    const interval = setInterval(() => {
      fetchStatus();
    }, 15000);

    return () => clearInterval(interval);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [horizon]);

  // Hacer scroll automático interno de la terminal cuando lleguen nuevos logs
  useEffect(() => {
    if (terminalContainerRef.current) {
      terminalContainerRef.current.scrollTop = terminalContainerRef.current.scrollHeight;
    }
  }, [data.logs]);

  const handleStartTournament = async () => {
    setLoading(true);
    setIngestStatus({ type: '', message: '' });
    try {
      await axios.post(`${API_URL}/start?horizon=${horizon}`);
      fetchStatus();
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const toggleModel = (modelName) => {
    setActiveModels(prev => ({
      ...prev,
      [modelName]: !prev[modelName]
    }));
  };

  // Enviar ingesta manual
  const handleManualIngest = async (e) => {
    e.preventDefault();
    if (!inputFecha || !inputTasa) {
      setIngestStatus({ type: 'error', message: 'Por favor complete la fecha y la tasa.' });
      return;
    }

    try {
      setLoading(true);
      setIngestStatus({ type: 'info', message: 'Ingresando registro y disparando reentrenamiento...' });
      
      // Formatear fecha YYYY-MM-DD -> DD-MM-YYYY
      const parts = inputFecha.split('-');
      const formattedDate = `${parts[2]}-${parts[1]}-${parts[0]}`;

      const response = await axios.post('http://localhost:8000/api/data/append-manual', {
        fecha: formattedDate,
        tasa_tab: parseFloat(inputTasa)
      });

      setIngestStatus({ type: 'success', message: response.data.message });
      setInputFecha('');
      setInputTasa('');
      fetchStatus();
    } catch (err) {
      const errMsg = err.response?.data?.detail || 'Ocurrió un error al ingresar el registro.';
      setIngestStatus({ type: 'error', message: errMsg });
    } finally {
      setLoading(false);
    }
  };

  // Escanear carpeta de Descargas de Windows
  const handleScanDownloads = async () => {
    try {
      setScanningDownloads(true);
      setIngestStatus({ type: 'info', message: 'Escaneando carpeta C:\\Users\\preusc\\Downloads...' });
      
      const response = await axios.post('http://localhost:8000/api/data/import-cbf-excel');
      setIngestStatus({ type: 'success', message: response.data.message });
      fetchStatus();
    } catch (err) {
      const errMsg = err.response?.data?.detail || 'No se encontraron archivos nuevos en Descargas.';
      setIngestStatus({ type: 'error', message: errMsg });
    } finally {
      setScanningDownloads(false);
    }
  };

  // Sincronizar directo desde la web oficial de la CBF
  const handleSyncWebCBF = async () => {
    try {
      setSyncingWeb(true);
      setIngestStatus({ type: 'info', message: 'Sincronizando directamente desde la web de la CBF...' });
      
      const response = await axios.post('http://localhost:8000/api/data/sync-cbf-web');
      setIngestStatus({ type: 'success', message: response.data.message });
      fetchStatus();
    } catch (err) {
      const errMsg = err.response?.data?.detail || 'Error al conectar y sincronizar con la CBF.';
      setIngestStatus({ type: 'error', message: errMsg });
    } finally {
      setSyncingWeb(false);
    }
  };

  // Manejo de Drag & Drop de archivos
  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      handleFileProcess(file);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      handleFileProcess(file);
    }
  };

  const handleFileProcess = async (file) => {
    const ext = file.name.split('.').pop().toLowerCase();
    if (ext !== 'csv' && ext !== 'xlsx' && ext !== 'xls') {
      setIngestStatus({ type: 'error', message: 'Formato inválido. Suba archivos CSV o Excel (.xlsx/.xls).' });
      return;
    }

    try {
      setLoading(true);
      setIngestStatus({ type: 'info', message: `Procesando archivo '${file.name}'...` });
      
      const formData = new FormData();
      formData.append('file', file);

      const response = await axios.post('http://localhost:8000/api/data/upload-file', formData, {
        headers: {
          'Content-Type': 'multipart/form-data'
        }
      });

      setIngestStatus({ type: 'success', message: response.data.message });
      setSelectedFile(null);
      fetchStatus();
    } catch (err) {
      const errMsg = err.response?.data?.detail || 'Error al procesar el archivo.';
      setIngestStatus({ type: 'error', message: errMsg });
    } finally {
      setLoading(false);
    }
  };

  // Preparar datos para Recharts
  const chartData = [];
  if (data.automl && data.automl.test_dates) {
    const dates = data.automl.test_dates;
    const actuals = data.automl.actual_values;
    const forecasts = data.automl.forecast_values;
    const confUpper = data.automl.confidence_upper || [];
    const confLower = data.automl.confidence_lower || [];
    const allForecasts = data.automl.all_forecasts || {};
    
    for (let i = 0; i < dates.length; i++) {
      const row = {
        date: dates[i],
        Real: actuals[i],
        Prediccion: forecasts[i],
        "Límite Sup (95%)": confUpper[i],
        "Límite Inf (95%)": confLower[i]
      };
      
      // Inyectar curvas de otros modelos
      Object.keys(allForecasts).forEach(m => {
        row[m] = allForecasts[m][i];
      });
      
      chartData.push(row);
    }
  }

  return (
    <div className="dashboard-container">
      <header>
        <div>
          <h1>Tasa TAB - Motor AutoML v3.0</h1>
          <p style={{ margin: 0, color: 'var(--text-muted)' }}>Plataforma Predictiva de Series Financieras & Optimización Bayesiana</p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          {/* Selector de Horizonte Predictivo */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span style={{ fontSize: '0.9rem', color: 'var(--text-muted)' }}>Proyección:</span>
            <select 
              className="select-horizon"
              value={horizon}
              onChange={(e) => setHorizon(Number(e.target.value))}
              disabled={data.status === 'running'}
            >
              <option value={7}>7 días (Corto Plazo)</option>
              <option value={30}>30 días (Mensual)</option>
              <option value={90}>90 días (Trimestral)</option>
              <option value={180}>180 días (Semestral)</option>
              <option value={365}>365 días (1 Año)</option>
            </select>
          </div>

          <span className={`status-badge status-${data.status}`}>
            Estado: {data.status.toUpperCase()}
          </span>
          
          <button 
            className="btn-primary" 
            onClick={handleStartTournament}
            disabled={data.status === 'running' || loading}
          >
            {data.status === 'running' ? 'Entrenando Modelos...' : 'Iniciar Torneo de Pronósticos'}
          </button>
        </div>
      </header>

      <div className="grid-layout">
        
        <div className="top-row-layout">
          {/* Lado Principal - Grafico */}
          <div className="panel chart-panel">
            <h3 className="section-title">
              Visualizador de Series Temporales {data.automl ? `— Ganador: ${data.automl.winner}` : ''}
            </h3>
            
            {chartData.length > 0 ? (
              <div style={{ width: '100%', height: 500 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis dataKey="date" stroke="#94a3b8" minTickGap={30} />
                    <YAxis domain={['auto', 'auto']} stroke="#94a3b8" />
                    <Tooltip 
                      contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155' }}
                      itemStyle={{ color: '#e2e8f0' }}
                    />
                    <Legend />
                    
                    {/* Serie Real Histórica */}
                    <Line type="monotone" dataKey="Real" stroke="#94a3b8" strokeWidth={2} dot={false} name="Tasa TAB Real" />
                    
                    {/* Predicción del Modelo Ganador */}
                    <Line type="monotone" dataKey="Prediccion" stroke="#3b82f6" strokeWidth={3} dot={false} name={`Predicción (${data.automl?.winner})`} />
                    
                    {/* Cono de Incertidumbre (Intervalo de Confianza 95%) */}
                    <Line type="monotone" dataKey="Límite Sup (95%)" stroke="#3b82f6" strokeWidth={1} strokeDasharray="5 5" dot={false} legendType="none" />
                    <Line type="monotone" dataKey="Límite Inf (95%)" stroke="#3b82f6" strokeWidth={1} strokeDasharray="5 5" dot={false} legendType="none" />
                    
                    {/* Curvas Comparativas Opcionales */}
                    {data.automl && data.automl.scoreboard.map((s) => {
                      const mName = s.model;
                      if (activeModels[mName]) {
                        return (
                          <Line 
                            key={mName}
                            type="monotone" 
                            dataKey={mName} 
                            stroke={MODEL_COLORS[mName.toUpperCase()] || "#a855f7"} 
                            strokeWidth={2} 
                            dot={false}
                            name={`Pred. ${mName}`}
                          />
                        );
                      }
                      return null;
                    })}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div style={{ display: 'flex', height: '100%', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)' }}>
                Inicia el torneo AutoML para visualizar los resultados analíticos
              </div>
            )}
          </div>

          {/* Panel Ingesta - Centro de Control de Datos e Ingesta */}
          <div className="panel ingest-panel">
            <h3 className="section-title">Centro de Control & Ingesta de Datos</h3>
            
            {/* Estado de Ingesta / Notificaciones */}
            {ingestStatus.message && (
              <div className={`ingest-alert alert-${ingestStatus.type}`}>
                <span className="alert-icon">
                  {ingestStatus.type === 'success' && '✅'}
                  {ingestStatus.type === 'error' && '❌'}
                  {ingestStatus.type === 'info' && 'ℹ️'}
                </span>
                <div className="alert-content">{ingestStatus.message}</div>
              </div>
            )}

            {/* Animación "Auto-Corrección en Curso" */}
            {data.status === 'running' && (
              <div className="autotrain-pulse">
                <span className="pulse-dot"></span>
                <span className="pulse-text">Auto-Corrección del Modelo en Curso...</span>
              </div>
            )}

            {/* Ingesta Manual */}
            <div className="ingest-section">
              <h4 className="subsection-title">Ingreso Manual de Registro</h4>
              <form onSubmit={handleManualIngest} className="manual-form">
                <div className="form-group">
                  <label htmlFor="inputFecha">Fecha:</label>
                  <input
                    type="date"
                    id="inputFecha"
                    value={inputFecha}
                    onChange={(e) => setInputFecha(e.target.value)}
                    required
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="inputTasa">Tasa TAB UF 360 (%):</label>
                  <input
                    type="number"
                    id="inputTasa"
                    step="0.0001"
                    placeholder="Ej: 3.1250"
                    value={inputTasa}
                    onChange={(e) => setInputTasa(e.target.value)}
                    required
                  />
                </div>
                <button type="submit" className="btn-secondary" disabled={data.status === 'running' || loading}>
                  {loading ? 'Procesando...' : 'Agregar & Reentrenar'}
                </button>
              </form>
            </div>

            {/* Drag & Drop de Archivo */}
            <div className="ingest-section">
              <h4 className="subsection-title">Acoplar Archivo CSV / Excel</h4>
              <div
                className={`drop-zone ${dragActive ? 'drag-active' : ''}`}
                onDragEnter={handleDrag}
                onDragOver={handleDrag}
                onDragLeave={handleDrag}
                onDrop={handleDrop}
                onClick={() => document.getElementById('fileInput').click()}
              >
                <div className="drop-zone-content">
                  <span className="drop-icon">📂</span>
                  <p>Arrastre su archivo CSV o Excel aquí o haga clic para buscar</p>
                  <span className="drop-hint">Formatos: .csv, .xlsx, .xls</span>
                </div>
                <input
                  type="file"
                  id="fileInput"
                  className="hidden-file-input"
                  accept=".csv,.xlsx,.xls"
                  onChange={handleFileChange}
                  style={{ display: 'none' }}
                />
              </div>
            </div>

            {/* Enlaces y Acciones Rápidas */}
            <div className="ingest-section actions-section">
              <h4 className="subsection-title">Sincronización CBF</h4>
              <p className="section-description">
                Descargue el archivo de tasas históricas directamente desde el portal oficial de Chilean Benchmarks Facility (CBF) y cárguelo, o escanee su carpeta de Descargas de Windows.
              </p>
              <div className="action-buttons">
                <a
                  href="https://cbf.cl/chilean-benchmarks/datos-historicos/?lang=es"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn-link"
                >
                  🔗 Portal CBF
                </a>
                <button
                  onClick={handleScanDownloads}
                  className="btn-secondary btn-scan"
                  disabled={data.status === 'running' || scanningDownloads}
                >
                  {scanningDownloads ? 'Escaneando...' : '🔍 Escanear Descargas'}
                </button>
              </div>
              <button
                onClick={handleSyncWebCBF}
                className="btn-primary btn-sync-web"
                disabled={data.status === 'running' || syncingWeb}
                style={{ width: '100%', marginTop: '0.75rem', background: 'linear-gradient(135deg, #2563eb, #1d4ed8)' }}
              >
                {syncingWeb ? '🔄 Sincronizando...' : '🌐 Sincronizar Directo desde Web CBF'}
              </button>
            </div>
          </div>
        </div>

        {/* Sub-paneles agrupados abajo */}
        <div className="bottom-panels">
          
          {/* Panel 1: EDA */}
          <div className="panel">
            <h3 className="section-title">Análisis Exploratorio (EDA)</h3>
            {data.eda ? (
              <div>
                <div className="metric-row">
                  <span>Estabilidad (Dickey-Fuller):</span>
                  <span style={{ color: data.eda.is_stationary ? '#10b981' : '#ef4444' }}>
                    {data.eda.is_stationary ? '✅ Estacionaria' : '❌ No Estacionaria'}
                  </span>
                </div>
                <div className="metric-row">
                  <span>P-Value Ponderado:</span>
                  <span>{data.eda.p_value.toFixed(4)}</span>
                </div>
                <hr style={{ borderColor: '#334155', margin: '1rem 0' }}/>
                <p style={{ margin: '0 0 0.5rem 0', fontSize: '0.9rem', color: 'var(--text-muted)' }}>Impacto Exógenas (Fuerza Lineal):</p>
                {data.eda.exogenous_correlation && Object.entries(data.eda.exogenous_correlation).map(([key, val]) => (
                  <div className="metric-row" key={key}>
                    <span>{key.toUpperCase()}</span>
                     <span>{(val * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            ) : (
               <span style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>Esperando simulación del torneo...</span>
            )}
          </div>

          {/* Panel 2: Leaderboard de Modelos */}
          <div className="panel">
            <h3 className="section-title">Leaderboard & Comparación</h3>
            {data.automl ? (
              <div style={{ overflowX: 'auto' }}>
                <table className="scoreboard-table">
                  <thead>
                    <tr>
                      <th style={{ width: '40px' }}>Ver</th>
                      <th>Algoritmo</th>
                      <th>MAE</th>
                      <th>RMSE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.automl.scoreboard.map((s, idx) => {
                      const isWinner = idx === 0;
                      return (
                        <tr key={idx} style={{ backgroundColor: isWinner ? 'rgba(59, 130, 246, 0.05)' : 'transparent' }}>
                          <td style={{ textAlign: 'center' }}>
                            <input 
                              type="checkbox"
                              checked={!!activeModels[s.model]}
                              onChange={() => toggleModel(s.model)}
                              disabled={isWinner} // El ganador siempre se muestra por defecto
                              style={{ cursor: 'pointer' }}
                            />
                          </td>
                          <td style={{ fontWeight: isWinner ? 'bold' : 'normal' }}>
                            {isWinner && '🏆 '}
                            {s.model}
                          </td>
                          <td>{s.mae.toFixed(4)}</td>
                          <td>{s.rmse.toFixed(4)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <span style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>El rank se completará al evaluar los resultados.</span>
            )}
          </div>

          {/* Panel 3: Terminal de Logs en Vivo */}
          <div className="panel">
            <h3 className="section-title">Monitor de Consola en Vivo</h3>
            <div ref={terminalContainerRef} className="live-terminal">
              {data.logs && data.logs.length > 0 ? (
                data.logs.map((log, idx) => (
                  <div key={idx} className="terminal-line">
                    <span className="terminal-prompt">&gt;</span> {log}
                  </div>
                ))
              ) : (
                <div style={{ color: '#64748b', fontStyle: 'italic', fontSize: '0.85rem' }}>
                  Sistema listo en espera de comandos de simulación.
                </div>
              )}
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}

export default App;

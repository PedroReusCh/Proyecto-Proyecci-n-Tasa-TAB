import { useState, useMemo, useCallback } from 'react';
import { automlService } from './services/automlService';
import { useAutoMLPolling } from './hooks/useAutoMLPolling';
import { normalizeStatusPayload, reconcileActiveModels } from './utils/normalizers';
import HeaderControls from './components/HeaderControls';
import ForecastChart from './components/ForecastChart';
import IngestPanel from './components/IngestPanel';
import EdaPanel from './components/EdaPanel';
import LeaderboardPanel from './components/LeaderboardPanel';
import LiveTerminal from './components/LiveTerminal';
import './App.css';

function App() {
  const [horizon, setHorizon] = useState(30);
  const { data: rawData, networkError, refreshNow } = useAutoMLPolling(horizon);
  const data = useMemo(() => normalizeStatusPayload(rawData), [rawData]);

  const [modelSelection, setModelSelection] = useState({ scope: '', selected: {} });
  const [pendingAction, setPendingAction] = useState(null);
  const [ingestStatus, setIngestStatus] = useState({ type: '', message: '' });

  const winner = data.automl?.winner || '';
  const selectionScope = `${horizon}::${winner}`;
  const isBusy = data.status === 'running' || pendingAction !== null;

  const activeModels = useMemo(() => {
    if (modelSelection.scope !== selectionScope) return {};
    return reconcileActiveModels(modelSelection.selected, data.automl?.scoreboard, winner);
  }, [modelSelection, selectionScope, data.automl?.scoreboard, winner]);

  const toggleModel = useCallback((modelName) => {
    setModelSelection((prev) => {
      const base = prev.scope === selectionScope ? prev.selected : {};
      return { scope: selectionScope, selected: { ...base, [modelName]: !base[modelName] } };
    });
  }, [selectionScope]);

  const runAction = async (actionKey, infoMessage, task, fallbackError, onSuccess) => {
    setPendingAction(actionKey);
    setIngestStatus(infoMessage ? { type: 'info', message: infoMessage } : { type: '', message: '' });
    try {
      const res = await task();
      if (onSuccess) onSuccess(res);
      refreshNow();
      return true;
    } catch (err) {
      setIngestStatus({ type: 'error', message: err.response?.data?.detail || fallbackError });
      return false;
    } finally {
      setPendingAction(null);
    }
  };

  const handleStartTournament = () => runAction(
    'start',
    '',
    () => automlService.startTournament(horizon),
    'Ocurrió un error al iniciar el torneo AutoML.',
    (res) => {
      if (res?.started === false || res?.message) {
        setIngestStatus({ type: 'info', message: res.message || 'El entrenamiento ya está en curso.' });
      }
    }
  );

  const handleManualIngest = async (inputFecha, inputTasa) => {
    if (!inputFecha || !inputTasa) {
      setIngestStatus({ type: 'error', message: 'Por favor complete la fecha y la tasa.' });
      return false;
    }
    const [yyyy, mm, dd] = inputFecha.split('-');
    return runAction(
      'manual',
      'Ingresando registro y disparando reentrenamiento...',
      () => automlService.appendManual({ fecha: `${dd}-${mm}-${yyyy}`, tasa_tab: parseFloat(inputTasa) }, horizon),
      'Ocurrió un error al ingresar el registro.',
      (res) => setIngestStatus({ type: 'success', message: res.message })
    );
  };

  const handleFileProcess = (file) => {
    if (isBusy || !file) return;
    const ext = file.name.split('.').pop().toLowerCase();
    if (ext !== 'csv' && ext !== 'xlsx' && ext !== 'xls') {
      setIngestStatus({ type: 'error', message: 'Formato inválido. Suba archivos CSV o Excel (.xlsx/.xls).' });
      return;
    }
    runAction(
      'upload',
      `Procesando archivo '${file.name}'...`,
      () => automlService.uploadFile(file, horizon),
      'Error al procesar el archivo.',
      (res) => setIngestStatus({ type: 'success', message: res.message })
    );
  };

  return (
    <div className="dashboard-container">
      <HeaderControls
        horizon={horizon}
        onHorizonChange={setHorizon}
        status={data.status}
        startingTournament={pendingAction === 'start'}
        isBusy={isBusy}
        onStartTournament={handleStartTournament}
      />
      {networkError && (
        <div className="ingest-alert alert-error" role="alert">
          <span className="alert-icon">⚠️</span>
          <div className="alert-content">{networkError}</div>
        </div>
      )}
      <div className="grid-layout">
        <div className="top-row-layout">
          <ForecastChart automl={data.automl} activeModels={activeModels} />
          <IngestPanel
            status={data.status}
            ingestStatus={ingestStatus}
            isBusy={isBusy}
            submittingManual={pendingAction === 'manual'}
            uploadingFile={pendingAction === 'upload'}
            scanningDownloads={pendingAction === 'scan'}
            syncingWeb={pendingAction === 'sync'}
            onManualIngest={handleManualIngest}
            onFileProcess={handleFileProcess}
            onScanDownloads={() => runAction('scan', 'Escaneando carpeta de Descargas configurada en el servidor...', () => automlService.importCbfExcel(horizon), 'No se encontraron archivos nuevos en Descargas.', (r) => setIngestStatus({ type: 'success', message: r.message }))}
            onSyncWebCBF={() => runAction('sync', 'Sincronizando directamente desde la web de la CBF...', () => automlService.syncCbfWeb(horizon), 'Error al conectar y sincronizar con la CBF.', (r) => setIngestStatus({ type: 'success', message: r.message }))}
          />
        </div>
        <div className="bottom-panels">
          <EdaPanel eda={data.eda} />
          <LeaderboardPanel automl={data.automl} activeModels={activeModels} onToggleModel={toggleModel} />
          <LiveTerminal logs={data.logs} />
        </div>
      </div>
    </div>
  );
}

export default App;

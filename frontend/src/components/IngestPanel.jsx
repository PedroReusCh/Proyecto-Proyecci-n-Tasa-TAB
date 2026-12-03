import { useState, useRef } from 'react';
import { validateManualRecord, validateUploadFile } from '../utils/validators';

/**
 * Panel lateral de ingesta manual, carga de archivos CSV/Excel y sincronización CBF.
 */
export function IngestPanel({
  status,
  ingestStatus,
  isBusy,
  submittingManual,
  uploadingFile,
  scanningDownloads,
  syncingWeb,
  onManualIngest,
  onFileProcess,
  onScanDownloads,
  onSyncWebCBF,
}) {
  const [inputFecha, setInputFecha] = useState('');
  const [inputTasa, setInputTasa] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [localValidationError, setLocalValidationError] = useState('');
  const fileInputRef = useRef(null);

  const displayedStatus = localValidationError
    ? { type: 'error', message: localValidationError }
    : ingestStatus;

  const handleSubmit = async (e) => {
    e.preventDefault();
    const validation = validateManualRecord(inputFecha, inputTasa);
    if (!validation.valid) {
      setLocalValidationError(validation.error);
      return;
    }
    setLocalValidationError('');
    const succeeded = await onManualIngest(inputFecha, inputTasa);
    if (succeeded) {
      setInputFecha('');
      setInputTasa('');
    }
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (isBusy) return;
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const processSelectedFile = (file) => {
    if (!file || isBusy) return;
    const validation = validateUploadFile(file);
    if (!validation.valid) {
      setLocalValidationError(validation.error);
      return;
    }
    setLocalValidationError('');
    onFileProcess(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (isBusy) return;
    if (e.dataTransfer?.files && e.dataTransfer.files[0]) {
      processSelectedFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) {
      processSelectedFile(file);
    }
  };

  return (
    <div className="panel ingest-panel">
      <h3 className="section-title">Centro de Control &amp; Ingesta de Datos</h3>

      {displayedStatus?.message && (
        <div className={`ingest-alert alert-${displayedStatus.type || 'info'}`} role="alert" aria-live="polite">
          <span className="alert-icon">
            {displayedStatus.type === 'success' && '✅'}
            {displayedStatus.type === 'error' && '❌'}
            {displayedStatus.type === 'info' && 'ℹ️'}
          </span>
          <div className="alert-content">{displayedStatus.message}</div>
        </div>
      )}

      {status === 'running' && (
        <div className="autotrain-pulse">
          <span className="pulse-dot"></span>
          <span className="pulse-text">Auto-Corrección del Modelo en Curso...</span>
        </div>
      )}

      <div className="ingest-section">
        <h4 className="subsection-title">Ingreso Manual de Registro</h4>
        <form onSubmit={handleSubmit} className="manual-form" noValidate>
          <div className="form-group">
            <label htmlFor="inputFecha">Fecha:</label>
            <input
              type="date"
              id="inputFecha"
              value={inputFecha}
              onChange={(e) => {
                setLocalValidationError('');
                setInputFecha(e.target.value);
              }}
              required
            />
          </div>
          <div className="form-group">
            <label htmlFor="inputTasa">Tasa TAB UF 360 (%):</label>
            <input
              type="number"
              id="inputTasa"
              step="0.0001"
              min="0"
              max="100"
              placeholder="Ej: 3.1250"
              value={inputTasa}
              onChange={(e) => {
                setLocalValidationError('');
                setInputTasa(e.target.value);
              }}
              required
            />
          </div>
          <button type="submit" className="btn-secondary" disabled={isBusy}>
            {submittingManual ? 'Ingresando...' : 'Agregar & Reentrenar'}
          </button>
        </form>
      </div>

      <div className="ingest-section">
        <h4 className="subsection-title">Acoplar Archivo CSV / Excel</h4>
        <div
          className={`drop-zone ${dragActive ? 'drag-active' : ''}`}
          role="button"
          tabIndex={0}
          aria-label="Cargar archivo CSV o Excel"
          aria-disabled={isBusy}
          onDragEnter={handleDrag}
          onDragOver={handleDrag}
          onDragLeave={handleDrag}
          onDrop={handleDrop}
          onClick={() => {
            if (!isBusy) {
              fileInputRef.current?.click();
            }
          }}
          onKeyDown={(e) => {
            if (!isBusy && (e.key === 'Enter' || e.key === ' ')) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
        >
          <div className="drop-zone-content">
            <span className="drop-icon">📂</span>
            <p>
              {uploadingFile
                ? 'Subiendo y procesando archivo...'
                : 'Arrastre su archivo CSV o Excel aquí o haga clic para buscar'}
            </p>
            <span className="drop-hint">Formatos: .csv, .xlsx, .xls (máx. 10 MB)</span>
          </div>
          <input
            ref={fileInputRef}
            type="file"
            id="fileInput"
            className="hidden-file-input"
            accept=".csv,.xlsx,.xls"
            disabled={isBusy}
            onChange={handleFileChange}
          />
        </div>
      </div>

      <div className="ingest-section actions-section">
        <h4 className="subsection-title">Sincronización CBF</h4>
        <p className="section-description">
          Descargue el archivo de tasas históricas directamente desde el portal oficial de Chilean Benchmarks Facility (CBF) y cárguelo, o escanee la carpeta de Descargas configurada.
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
            type="button"
            onClick={() => {
              setLocalValidationError('');
              onScanDownloads();
            }}
            className="btn-secondary btn-scan"
            disabled={isBusy}
          >
            {scanningDownloads ? 'Escaneando...' : '🔍 Escanear Descargas'}
          </button>
        </div>
        <button
          type="button"
          onClick={() => {
            setLocalValidationError('');
            onSyncWebCBF();
          }}
          className="btn-primary btn-sync-web"
          disabled={isBusy}
        >
          {syncingWeb ? '🔄 Sincronizando...' : '🌐 Sincronizar Directo desde Web CBF'}
        </button>
      </div>
    </div>
  );
}

export default IngestPanel;

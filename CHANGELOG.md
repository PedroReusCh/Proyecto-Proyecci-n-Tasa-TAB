# Registro de Cambios (`CHANGELOG.md`)

Todos los cambios notables de este proyecto se documentan en este archivo.

El formato se basa en [Keep a Changelog](https://keepachangelog.com/es-ES/1.0.0/) y este proyecto se adhiere a [Semantic Versioning](https://semver.org/lang/es/).

---

## [3.1.1] - 2026-12-03

Remediación del despliegue en **Streamlit Community Cloud** (`https://proyeccion-tab-uf.streamlit.app/`) e incorporación del motor automatizado de **Validación de Cumplimiento y Auditoría de Mejores Prácticas**.

### Agregado
- **Punto de Entrada y Configuración Streamlit Community Cloud:**
  - Aplicación interactiva `app.py` acoplada directamente al motor `backend.*` (Enfoque A Cero-Fuga, *Walk-Forward CV*, calendario hábil chileno, intervalos **Split Conformal** al 95%, EDA, XAI e ingesta multimodal segura).
  - Configuración `.streamlit/config.toml` (`headless = true`, `maxUploadSize = 10`, `gatherUsageStats = false`, manteniendo activa la protección XSRF) y `packages.txt` (`libgomp1` para OpenMP en Debian Linux).
  - Servicio `backend/services/cloud_runner.py` con exclusión mutua multi-sesión (`_streamlit_pipeline_lock`), aislamiento escribible atómico (`TAB_DATA_DIR`, `KERAS_HOME`, `MPLCONFIGDIR`), cotas de horizonte (`7..365`), perfiles optimizados en memoria (`< 1 GB RAM`) y validación estricta de ingesta mediante `ManualRecord` y `TabRowSchema`.
- **Motor Automatizado de Cumplimiento y Auditoría (`backend/services/compliance_service.py`):**
  - Verificación programática exhaustiva de **25 controles** sobre las 4 Olas de Fase 2 (`BE-01..14`, `FE-01..12`, `ML-01..12`) y Cloud: documentación raíz, seguridad OWASP/12-Factor, esquemas anti-NaN/Inf y `response_model`, concurrencia atómica, higiene AST (`0 print()`, `0 sys.path`), causalidad Enfoque A, invarianza multi-paso cero-oráculo, Split Conformal, HPO/DL, frontend modular (`AbortController`, `MODEL_COLORS` 1:1:1) y carga perezosa Cloud.
  - Integración automática del dictamen al cierre de `run_tests.py` (con resolución de rutas relativas y formato limpio) y en la pestaña **Cumplimiento y Auditoría** de `app.py`, respaldada por 10 pruebas automatizadas e integrales con `streamlit.testing.v1.AppTest` (`backend/tests/test_streamlit_cloud_and_compliance.py`).

### Corregido
- **Resolución de Dependencias Multi-Python, Carga Perezosa Real y Resiliencia en Streamlit Cloud (`requirements.txt`, `reproducibility.py`, `orchestrator.py`, `app.py`):**
  - Declaración explícita de `streamlit==1.68.0`, `plotly==7.2.0` e índice CPU oficial de PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`) con `torch==2.15.0+cpu` y `tensorflow-cpu==2.22.0` en Linux, evitando la descarga de >4.5 GB de librerías NVIDIA CUDA en contenedores CPU.
  - Marcadores PEP 508 para `numpy` y `xgboost` compatibles simultáneamente con Python `3.11` (`python:1-3.11-bookworm` en Streamlit Cloud) y Python `3.12`/`3.13` (`Dockerfile.backend` y entorno local).
  - Control selectivo de semillas (`seed_tensorflow`, `seed_torch`) en `set_global_seed` y `_determine_dl_seed_flags` en `orchestrator.py` / `cloud_runner.py`, eliminando la importación ansiosa de TensorFlow (~550 MB) y PyTorch (~350 MB) en perfiles estadísticos/tabulares y previniendo fallos `PermissionError` sobre `~/.keras/keras.json`.
  - Protección de caché compartido en `app.py` (`_HealthyPipelineCache`) para no retener corridas con `exogenous_degraded=True` tras fallos transitorios de `mindicador.cl`, y alineación defensiva de vectores en `_build_forecast_figure`.

---

## [3.1.0] - 2026-12-03

Remediación integral y evolución arquitectónica **Fase 2 (Olas 1–4)** abarcando seguridad, concurrencia, rigor metodológico ML/DL (Enfoque A + Split Conformal), observabilidad, modularización y suite completa de pruebas en backend y frontend.

### Agregado
- **Seguridad y Configuración 12-Factor (`BE-01`, `BE-04`, `BE-05`, `BE-10`):**
  - Módulo `backend/config.py` (`Settings` con prefijo `TAB_`) para externalizar rutas (`/app/data`), orígenes CORS (`TAB_CORS_ORIGINS`), clave opcional `X-API-Key` (`TAB_API_KEY`), parámetros de vigilancia y semilla global (`PYTHONHASHSEED=42`).
  - Utilidad `backend/utils/file_io.py` con escrituras atómicas (`NamedTemporaryFile` + `fsync` + `os.replace`) y respaldo automático `*.corrupt.<ts>` ante JSON dañados.
  - Descarga web multiplataforma anti-SSRF con `httpx` validando esquema `https`, dominio `cbf.cl`/`www.cbf.cl`, redirecciones, límite de 25 MB y firma ZIP `PK\x03\x04`.
  - Endurecimiento Docker (`python:3.13-slim`, usuario no privilegiado `appuser`, `.dockerignore`, volumen `/app/data`, Nginx con proxy `/api/`, gzip y cabeceras de seguridad).
- **Observabilidad, Modularización y Resiliencia (`BE-08`, `BE-11`, `BE-12`, `BE-13`):**
  - Endpoint `GET /health` (`HealthResponse`) con `HEALTHCHECK` en Dockerfile y Compose.
  - Logging estructurado con trazabilidad `run_id` y extracción de servicios modulares en `backend/services/` (`cache_service.py`, `pipeline_service.py`, `watcher_service.py`).
  - Ciclo de vida `@asynccontextmanager async def lifespan(app)` con apagado ordenado del watcher mediante `threading.Event`.
- **Rigor ML/DL, Benchmark e Intervalos Conformales (`ML-04`..`ML-10`):**
  - *Expanding-Window Walk-Forward CV*, selección determinista por `mae` y reentrenamiento al 100% sobre días hábiles bancarios chilenos con emisión de `future_dates`, `future_forecast`, `future_upper` y `future_lower`.
  - Modelo de referencia `Naive (Benchmark)` y métricas financieras integrales (`mase`, `smape`, `directional_accuracy`, `bias`, `picp_95`, `winkler_score`).
  - Calibración empírica de intervalos al 95% mediante **Split Conformal** por paso de horizonte $s$ con validación *cross-conformal*.
  - Integración causal de `TPM`/`IPC` en `SARIMAX` y `Prophet`, más explicabilidad `winner_xai`.
- **Frontend Modular, Accesibilidad y Suite de Pruebas (`FE-01`..`FE-12`):**
  - Capa de servicios (`apiClient.js`, `automlService.js`), hook `useAutoMLPolling.js` con `AbortController`, `ErrorBoundary`, validadores/normalizadores y 6 componentes modulares.
  - Suite Vitest + Testing Library + jsdom (`npm --prefix frontend test`) y configuración `.coveragerc` (`source = backend`, `fail_under = 80`).

### Cambiado
- **Eliminación de Fugas Temporales — Enfoque A (`ML-01`, `ML-02`, `ML-03`):**
  - Causalidad estricta con `.shift(1)` en `backend/features/engineering.py`, rezago de publicación `ipc_publication_lag_days=14` y congelamiento causal de `TPM`/`IPC` al origen $T$.
  - *Direct-Horizon Conditioning* sobre $\Delta y_{t+s}$ en `boost_models.py` (con helper unificado `_prepare_optuna_splits`) y salida vectorial *MIMO* en `lstm_keras.py`/`lstm_torch.py`.
  - Calendario hábil bancario chileno estandarizado en `Prophet`, `Theta Method` y `N-BEATS`.
- **Concurrencia, Caché SHA-256 y Contratos (`BE-02`, `BE-03`, `BE-06`, `BE-07`, `BE-09`):**
  - `PipelineStateManager` protegido con `RLock` y exclusión mutua `_training_lock` con cola de reentrenamiento pendiente.
  - Firma de caché basada en SHA-256 del contenido `(df_tab, df_exo, PIPELINE_VERSION, horizon)` y registro `processed_downloads.json` por SHA-256 binario.
  - `GET /api/automl/status` en $O(1)$ sin llamadas bloqueantes a `mindicador.cl` y timeout global uniforme en el torneo.
- **Higiene y Nombres Canónicos (`BE-14`, `FE-12`):**
  - Consolidación de `MODEL_DISPLAY_NAMES` en `backend/automl/orchestrator.py` alineado 1:1 con `MODEL_COLORS` del frontend y eliminación de código muerto (`ADVANCED_DL`, `STATISTICAL_MODELS`).
  - Alineación de `GEMINI.md`, `README.md` y scripts `Iniciar_TAB_AutoML.bat` / `Detener_TAB_AutoML.bat` (`v3.1`, validación de proceso y cierre ordenado).

### Corregido
- Prevención de *Path Traversal* y DoS en `/api/data/upload-file` (límite 10 MB, sanitización de nombre y validación de firma binaria ZIP/OLE).
- Validación estricta contra `NaN`/`Inf` y tasas negativas en `TabRowSchema`, `ExogenousRowSchema`, `ManualRecord` y `run_eda`.
- Manejo de series cortas (`len < 20` / `len < max(seq_length + 2, 20)`) con retorno controlado `'error'` y estabilidad de gradientes en redes LSTM.
- Corrección de estilos globales residuales en frontend (`#root`), eliminación de renderizado duplicado del ganador en `ForecastChart` y mejoras de accesibilidad WCAG AA.

---

## [3.0.0] - 2026-03-01

Versión base operativa previa a Fase 2.

### Agregado
- Competencia AutoML multihilo con 11 algoritmos (`ARIMA`, `Prophet`, `Holt-Winters`, `Theta Method`, `XGBoost`, `LightGBM`, `CatBoost`, `ElasticNet`, `N-BEATS`, `LSTM Keras`, `LSTM PyTorch`) con optimización Optuna en modelos tabulares.
- Ingesta multimodal: registro manual, carga CSV/Excel, watchdog automático de descargas CBF y sincronización directa web CBF.
- Soporte para horizontes dinámicos de 7, 30, 90, 180 y 365 días hábiles.
- Interfaz React + Vite + Recharts con Leaderboard interactivo, sombreado de intervalos de confianza y terminal de logs con sondeo reactivo.
- Scripts nativos Windows (`Iniciar_TAB_AutoML.bat` y `Detener_TAB_AutoML.bat`) y configuración inicial Docker.

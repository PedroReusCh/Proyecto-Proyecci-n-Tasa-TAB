# Instrucciones Operativas para el Asistente de IA (Tasa TAB AutoML Engine v3.1)

Este archivo define las reglas de negocio, contratos de API, directrices técnicas, arquitectura de decisiones y el registro permanente de cambios que el asistente de inteligencia artificial (Gemini/Antigravity) **debe leer, interiorizar y cumplir sin excepción** al operar, refactorizar, depurar o extender este repositorio.

---

## 📋 Reglas Críticas Universales

1. **Idioma Exclusivo:** Toda asistencia, generación de código, comentarios en el código fuente, documentación y mensajes de error HTTP/UI deben redactarse **exclusivamente en español**, acorde a las necesidades del equipo financiero y de riesgo.
2. **Herramientas Gratuitas y Open-Source:** Toda librería, framework o servicio incorporado debe ser estrictamente gratuito y de código abierto.
3. **Verificación, TDD y Trazabilidad:** Antes de dar por finalizada cualquier tarea técnica:
   - Verificar explícitamente que las librerías necesarias estén instaladas en el entorno (`venv` / `frontend/node_modules`).
   - Aplicar ciclo **TDD (Rojo → Verde → Refactor)** junto a **YAGNI** y **DRY**.
   - Validar los cambios con pruebas automatizadas, linting y actualización documental (`GEMINI.md`, `README.md`, `CHANGELOG.md`).
4. **Tasa de Éxito al 100% y Cobertura Mínima (Regla de Oro):** Toda suite de pruebas unitarias (`pytest` vía `run_tests.py`) debe aprobar al **100%** (cero fallos) y cumplir con `fail_under = 80` configurado en `.coveragerc` sobre el paquete `backend`. En frontend, `npm --prefix frontend test`, `npm --prefix frontend run lint` (`0` warnings/errores) y `npm --prefix frontend run build` deben aprobar al `100%`.
5. **Validación Obligatoria de Cumplimiento y Auditoría al Cierre de Cada Tarea:** Al finalizar cualquier tarea técnica, refactorización, corrección o despliegue, es obligatorio ejecutar y reportar la **Validación de Cumplimiento y Auditoría de Mejores Prácticas** (`backend/services/compliance_service.py` integrada en `run_tests.py` y en la pestaña de auditoría de `app.py`), certificando documental, funcional y arquitectónicamente que el trabajo actual y previo cumple al `100%` con seguridad OWASP, configuración 12-Factor, concurrencia atómica, Enfoque A Cero-Fuga, intervalos Split Conformal, pruebas automatizadas y despliegue Cloud/Docker.

---

## 🏛️ Arquitectura y Contratos Técnicos (Fase 2 — v3.1)

### Capas del Backend (`backend.*`)
El backend opera como paquete único `backend.*` (sin manipulaciones de `sys.path` y con carga perezosa de modelos pesados):
- **`backend/config.py`**: Configuración 12-Factor mediante `pydantic_settings.BaseSettings` (`env_prefix="TAB_"`), logging estructurado con `run_id` (`RunIdFilter`) y cero `print(...)` en producción.
- **`backend/main.py`**: Ensamblador FastAPI con ciclo de vida `@asynccontextmanager async def lifespan(app)` (arranque/apagado limpio del watcher mediante `threading.Event`), CORS configurable (`TAB_CORS_ORIGINS`), sanitización de respuestas `500` con `error_id`, inyección por `app.state`/`Depends` y autenticación opcional **`X-API-Key`**.
- **`backend/services/`**:
  - `cache_service.py`: `PipelineStateManager` protegido por `threading.RLock()`, buffer de logs acotado (`MAX_UI_LOGS = 500`), caché inteligente basada en firma **SHA-256** de contenido `(df_tab, df_exo, PIPELINE_VERSION, horizon)` y escrituras atómicas.
  - `pipeline_service.py`: Orquestación del pipeline con exclusión mutua (`_training_lock`), cola de reentrenamiento pendiente (`retrain_pending` / `pending_horizon`), trazabilidad `run_id` y propagación de `exogenous_degraded`.
  - `watcher_service.py`: Hilo demonio cancelable que escanea descargas locales y sincronización web periódica respetando `active_horizon`.
  - `cloud_runner.py`: Adaptador DRY y seguro en memoria para ejecución directa en **Streamlit Community Cloud** (`app.py`), con exclusión mutua (`_streamlit_pipeline_lock`), aislamiento escribible atómico (`TAB_DATA_DIR`, `KERAS_HOME`, `MPLCONFIGDIR`), carga perezosa real sin importar TensorFlow/PyTorch en perfiles ligeros, validación estricta de `horizon` (`7..365`) e ingesta validada (`ManualRecord` / `TabRowSchema`).
  - `compliance_service.py`: Motor de auditoría programática exhaustiva (`run_compliance_audit`, 25 controles) que certifica empírica y estáticamente las 4 Olas de Fase 2 (`BE-01..14`, `FE-01..12`, `ML-01..12`), causalidad Enfoque A, cero fuga de oráculo, Split Conformal, higiene AST, seguridad y despliegue Cloud.
- **`backend/data/`**:
  - `ingestion.py` y `ingestion_manager.py`: Validación estricta con `TabRowSchema`, deduplicación atómica sobre CSV con `_csv_lock`, resolución portable de carpeta de descargas (`TAB_DOWNLOADS_DIR` / `CBF_DOWNLOADS_DIR` o `Path.home() / "Downloads"`), registro `processed_downloads.json` por **SHA-256** binario y cliente web multiplataforma **`httpx`** con validación anti-SSRF (`https` + `cbf.cl` / `www.cbf.cl`, límite 25 MB y firma ZIP `PK\x03\x04`).
  - `external_api.py`: Consulta concurrente con `ThreadPoolExecutor` + `requests.Session` + caché TTL para `TPM` e `IPC` desde `mindicador.cl` y rezago de publicación `ipc_publication_lag_days=14`.
- **`backend/utils/`**: `file_io.py` (escrituras atómicas + respaldo `*.corrupt.<ts>`), `schemas.py` (`TabRowSchema`, `ExogenousRowSchema` con `allow_inf_nan=False`, `ManualRecord` y modelos de respuesta) y `reproducibility.py` (`PYTHONHASHSEED=42` y generadores aislados).

### Contratos HTTP de la API (`app.routes` en `backend/main.py`)
| Método y Ruta | Parámetros | `response_model` | Descripción |
| :--- | :--- | :--- | :--- |
| `GET /` | — | `RootResponse` | Estado básico del servicio (`{"message": "AutoML Engine is running"}`). |
| `GET /health` | — | `HealthResponse` | Verifica legibilidad de `CSV_PATH`, estado del watcher y escritura en disco (`200` o `503`). |
| `POST /api/data/append-manual` | JSON `ManualRecord`, `?horizon=7..365` | `IngestResponse` | Ingresa registro manual (`DD-MM-YYYY`), valida, deduplica, invalida caché y reentrena. |
| `POST /api/data/upload-file` | Multipart `file` (`.csv`/`.xlsx`/`.xls`, máx 10 MB), `?horizon=7..365` | `IngestResponse` | Valida nombre seguro, tamaño, firma binaria (`PK\x03\x04`/`\xD0\xCF\x11\xE0`), esquema y reentrena. |
| `POST /api/data/import-cbf-excel` | `?horizon=7..365` | `IngestResponse` | Escanea la carpeta configurada (`CBF_DOWNLOADS_DIR` / `Path.home() / "Downloads"`) e importa Excel CBF. |
| `POST /api/data/sync-cbf-web` | `?horizon=7..365` | `SyncWebResponse` | Descarga segura con `httpx` anti-SSRF desde `cbf.cl`, deduplica y reentrena si hay cambios. |
| `POST /api/automl/start` | `?horizon=7..365` | `StartResponse` | Inicia torneo AutoML en segundo plano de forma atómica bajo `_state_lock`. |
| `GET /api/automl/status` | `?horizon=7..365` (opcional) | `StatusResponse` | Retorna estado, EDA, torneo, logs y pronósticos en $O(1)$ sin llamadas bloqueantes a red externa. |
| `GET /api/automl/history` | — | `list[HistoryEntry]` | Retorna el historial persistente (`automl_history.json`, máx. `MAX_HISTORY_ENTRIES = 200`). |

### Seguridad HTTP (`X-API-Key` Opcional y CORS)
- **Autenticación opcional `X-API-Key`:** Controlada por la variable `TAB_API_KEY`. Si está vacía o no configurada (uso local por defecto), la verificación queda desactivada. Si `TAB_API_KEY` está configurada, los endpoints mutantes (`POST /api/data/*` y `POST /api/automl/start`) exigen la cabecera `X-API-Key` validada con `hmac.compare_digest` (HTTP `401` si falta, `403` si es inválida). Los endpoints `GET` permanecen accesibles.
- **CORS:** Configurado mediante `TAB_CORS_ORIGINS` (por defecto `http://localhost:5173,http://127.0.0.1:5173`), sin comodín `*` con credenciales.

---

## 📈 Especificaciones de MLOps y Modelamiento Financiero

*   **Portafolio Canónico (`11 modelos` predictivos + `Naive (Benchmark)`):** El diccionario `MODEL_DISPLAY_NAMES` en `backend/automl/orchestrator.py` mantiene coincidencia 1:1 con `MODEL_COLORS` en `frontend/src/constants/models.js`:
    - Estadísticos/Benchmark: `"ARIMA"` (`SARIMAX` con `TPM`/`IPC`), `"Prophet"` (con `add_regressor`), `"Holt-Winters"`, `"Theta Method"`, `"Naive (Benchmark)"`.
    - Tabulares/Lineales con **Optuna** (`n_trials=30`, `TPESampler`, `MedianPruner`, particiones compartidas en `_prepare_optuna_splits` de `backend/models/boost_models.py`): `"XGBoost (Optuna)"`, `"LightGBM (Optuna)"`, `"CatBoost (Optuna)"`, `"ElasticNet (Optuna)"`.
    - Aprendizaje Profundo (*Deep Learning*): `"N-BEATS (NeuralForecast)"`, `"LSTM (Keras)"`, `"LSTM (PyTorch)"`.
*   **Enfoque A Cero-Fuga (`ML-01`, `ML-02`, `ML-03`, `ML-04`):**
    - Causalidad estricta en `backend/features/engineering.py` (`.shift(1)` en medias/desviaciones móviles, sin `interpolate`/`ffill` sobre `Tasa_TAB`).
    - Rezago de publicación del `IPC` (`ipc_publication_lag_days=14`) y congelamiento causal de `TPM`/`IPC` al último valor conocido en el origen $T$.
    - *Direct-Horizon Conditioning* sobre $\Delta y_{t+s}$ en `boost_models.py` (con `Tasa_TAB` $y_t$ en $X_t$, cota causal $t+s < T_{\text{train\_sub}}$ y submuestreo determinista para $h \ge 90$) y salida vectorial *MIMO* en `lstm_keras.py` / `lstm_torch.py`.
    - Calendario de días hábiles bancarios chilenos (`holidays.country_holidays('CL')` + lunes-viernes) y soporte uniforme `df_test=None, horizon=h` para reentrenamiento final al 100% tras *Expanding-Window Walk-Forward CV*.
*   **Métrica de Selección Primaria (MAE) y Métricas Financieras Integrales:** El torneo prioriza la minimización del **`mae`** promedio en *Walk-Forward CV*, con desempate determinista `(round(MAE, 8), round(RMSE, 8), model_name)`. Cada entrada del `scoreboard` y `winner_metrics` expone `mae`, `rmse`, `mase` (escalado respecto al Naive in-sample con guarda ante series constantes), `smape` (%), `directional_accuracy` (incluyendo `0.0 == 0.0`) y `bias` medio, junto con `picp_95` y `winkler_score` en `winner_metrics`.
*   **Baseline de Referencia (`Naive (Benchmark)`):** La competencia incluye al modelo de persistencia `Naive (Benchmark)` (`train_naive_persistence`, $\hat{y}_{T+k} = y_T$) junto a los 11 modelos predictivos para auditar si los algoritmos superan la persistencia trivial ($\text{MASE} < 1$).
*   **Interpretabilidad (XAI):** Los modelos exponen parámetros e importancias normalizadas de características (`TPM`, `IPC`, rezagos y paso de horizonte) en `winner_xai` y `automl_history.json`.
*   **Seguridad de Escalamiento:** En redes profundas (`N-BEATS` en `backend/models/advanced_dl.py` y `LSTM` en `lstm_keras.py`/`lstm_torch.py`), se garantiza robustez numérica mediante escalado local/adaptativo (`scaler_type='robust'`, `RobustScaler` ajustado solo en entrenamiento interno) y recorte de gradientes (`clipnorm=1.0` / `clip_grad_norm_`).
*   **Intervalo de Confianza al 95% (Split Conformal / Cuantiles Empíricos):** Los intervalos de predicción al 95% ($1 - \alpha = 0.95$) se calibran mediante **Split Conformal** con cuantiles empíricos por paso de horizonte $s$ sobre los residuales absolutos fuera de muestra $r_{k, s} = |y_{T_k + s} - \hat{y}_{T_k + s | T_k}|$ de *Walk-Forward CV*, agrupando pasos vecinos con tamaño muestral mínimo $n_s \ge 30$ (y validación *cross-conformal / leave-one-fold-out* para `picp_95` y `winkler_score`, objetivo $\text{PICP}_{95} \in [0.90, 0.98]$):
    $$\hat{q}_{0.95}(s) = \text{Quantile}_{\min\left(1,\; \frac{\lceil (n_s + 1)(0.95) \rceil}{n_s}\right)}\left(\{r_{k, j}\}\right), \quad [\max(0,\; \hat{y}_s - \hat{q}_{0.95}(s)),\; \hat{y}_s + \hat{q}_{0.95}(s)]$$

---

## ⚙️ Historial y Registro Permanente de Capacidades Operativas (v3.1)

1. **Entrenamiento Multihilo Concurrente con Timeout Global:** `orchestrator.py` utiliza `concurrent.futures.ThreadPoolExecutor` por pliegue de *Walk-Forward CV* con timeout uniforme en todos los modelos y límite en `as_completed`.
2. **Caché Inteligente SHA-256:** `CacheService` calcula firmas **SHA-256** del contenido efectivo `(df_tab, df_exo, PIPELINE_VERSION, horizon)` para invalidar ante cualquier edición histórica y recuperar instantáneamente resultados idénticos sin reentrenar.
3. **Múltiples Horizontes con Proyección Anual:** Soporte dinámico para horizontes de 7, 30, 90, 180 y 365 días hábiles bancarios chilenos (historia completa desde 2010 cuando `horizon >= 90`) con emisión de `future_dates`, `future_forecast`, `future_upper` y `future_lower`.
4. **Estado y Logs en Tiempo Real (`O(1)`):** El endpoint `/api/automl/status` responde en $O(1)$ desde memoria sincronizada sin llamadas salientes a `mindicador.cl`, entregando logs acotados (`MAX_UI_LOGS = 500`) al terminal interactivo del frontend.
5. **Visualización Financiera Interactiva:** El frontend modular React + Recharts superpone múltiples proyecciones desde el Leaderboard y renderiza el área sombreada de intervalos Split Conformal `[lower, upper]` junto con la extensión futura.
6. **Scripts Batch Windows Nativos (`v3.1`):** Arranque simplificado mediante `Iniciar_TAB_AutoML.bat` (`uvicorn backend.main:app --port 8000` + Vite) y detención segura en `Detener_TAB_AutoML.bat` validando nombre de proceso (`python.exe`/`uvicorn`/`node.exe`) con cierre ordenado previo.
7. **Ingesta Interactiva Segura y Deduplicada:** Ingesta manual (`ManualRecord`) y carga de archivos (`.csv`/`.xlsx`/`.xls`, máx 10 MB, validación de magia binaria y `TabRowSchema`) con escrituras atómicas en `Tasa TAB UF 360 .csv`.
8. **Watchdog en Segundo Plano Configurable:** Hilo cancelable gestionado por `lifespan` que monitorea la carpeta configurada vía `CBF_DOWNLOADS_DIR`/`TAB_DOWNLOADS_DIR` (o `Path.home() / "Downloads"` si existe) con registro `processed_downloads.json` indexado por **SHA-256** binario.
9. **Ingesta Web Directa Multiplataforma Anti-SSRF:** Descarga oficial desde `https://cbf.cl/chilean-benchmarks/datos-historicos/?lang=es` mediante **`httpx`** validando esquema `https`, dominio autorizado (`cbf.cl` / `www.cbf.cl`), redirecciones, tamaño máximo (25 MB) y firma ZIP `PK\x03\x04`.
10. **Despliegue Docker Endurecido:** Contenedor backend (`python:3.13-slim`, `USER appuser`, volumen `/app/data` con `TAB_DATA_DIR=/app/data`, `HEALTHCHECK` en `/health`) y frontend Nginx (`node:22-alpine` → `nginx:alpine`, proxy `/api/`, compresión gzip y cabeceras de seguridad).
11. **Despliegue Nativo en Streamlit Community Cloud y Auditoría Continua (`v3.1.1`):** Punto de entrada raíz `app.py` acoplado directamente a `backend.*` con `.streamlit/config.toml` (`headless = true`, protección XSRF activa y `maxUploadSize = 10`), `packages.txt` (`libgomp1`), `requirements.txt` compatible con Python `3.11`/`3.12`/`3.13` y wheels Linux CPU (`torch==2.15.0+cpu`, `tensorflow-cpu==2.22.0`), más dictamen automatizado de cumplimiento y auditoría (`compliance_service.py`).

# Proyecto Proyección Tasa TAB (`Tasa TAB AutoML Engine v3.1.1`)

El **Tasa TAB AutoML Engine** es una plataforma de Machine Learning y MLOps de grado financiero diseñada para automatizar la ingesta de datos, el análisis exploratorio y la proyección multi-horizonte de la Tasa Activa Bancaria (TAB UF 360 días) en Chile.

Integra recolección automática de datos desde la *Chilean Benchmarks Facility* (CBF), variables macroeconómicas exógenas (`TPM` e `IPC` desde `mindicador.cl`), ingeniería de características estrictamente causal (**Enfoque A**), un torneo competitivo concurrente de **11 modelos predictivos + `Naive (Benchmark)`**, calibración empírica de intervalos al 95% mediante **Split Conformal**, interpretabilidad (*XAI*) y validación continua de cumplimiento y auditoría de mejores prácticas.

🌐 **Despliegue Público en Streamlit Community Cloud:** [`https://proyeccion-tab-uf.streamlit.app/`](https://proyeccion-tab-uf.streamlit.app/) (`app.py`)

---

## 🏗️ Arquitectura Global (Fase 2 — v3.1)

La plataforma desacopla el motor analítico en Python/FastAPI de la interfaz interactiva en React + Vite:

* **Backend (`backend.*` en FastAPI + Stack ML/DL):**
  * **`backend/config.py`:** Configuración 12-Factor con `pydantic-settings` (`env_prefix="TAB_"`), logging estructurado con trazabilidad `run_id` y rutas configurables (`TAB_DATA_DIR`, `CBF_DOWNLOADS_DIR`, `TAB_CORS_ORIGINS`, `TAB_API_KEY`).
  * **`backend/main.py`:** Ensamblador FastAPI con ciclo de vida `lifespan` cancelable, inyección de dependencias (`app.state` / `Depends`), autenticación opcional `X-API-Key` y manejo seguro de errores con `error_id`.
  * **`backend/services/`:** Capa modular de servicios:
    * `cache_service.py`: `PipelineStateManager` sincronizado con `RLock`, buffer acotado de logs (`MAX_UI_LOGS = 500`) y caché inteligente por firma **SHA-256**.
    * `pipeline_service.py`: Orquestación de ingesta, EDA, features y torneo con exclusión mutua (`_training_lock`) y cola de reentrenamiento pendiente.
    * `watcher_service.py`: Vigilancia periódica en segundo plano de descargas locales e ingesta web CBF.
    * `cloud_runner.py` y `compliance_service.py`: Ejecución optimizada en memoria para **Streamlit Community Cloud** (`app.py`) y auditoría programática de cumplimiento de mejores prácticas.
  * **`backend/data/` y `backend/utils/`:** Ingesta segura validada con `TabRowSchema`/`ExogenousRowSchema`, escrituras atómicas (`file_io.py`), descarga web anti-SSRF con `httpx` (`https` + `cbf.cl`), extracción concurrente de `TPM`/`IPC` y reproducibilidad (`PYTHONHASHSEED=42`).
  * **`backend/automl/orchestrator.py`:** *Expanding-Window Walk-Forward CV*, ejecución multihilo con timeout global, selección determinista por `mae`, calibración **Split Conformal**, XAI y reentrenamiento al 100% sobre días hábiles bancarios chilenos.
* **Frontend (`frontend/` en React, Vite & Recharts):**
  * Arquitectura modular con `apiClient`/`automlService`, hook `useAutoMLPolling`, `ErrorBoundary`, normalizadores/validadores y componentes dedicados (`HeaderControls`, `ForecastChart`, `IngestPanel`, `EdaPanel`, `LeaderboardPanel`, `LiveTerminal`).
  * Superposición de curvas multimodelo, sombreado de intervalos Split Conformal `[lower, upper]` y extensión futura continua.

---

## 🧠 Portafolio de Modelos, Enfoque A y Métricas

### Modelos en Competencia (`11 modelos` + `Naive (Benchmark)`)
1. **Estadísticos y Referencia:** `ARIMA` (`SARIMAX` con `TPM`/`IPC`), `Prophet` (regresores `TPM`/`IPC` y días hábiles CL), `Holt-Winters`, `Theta Method` y `Naive (Benchmark)` (`train_naive_persistence`).
2. **Tabulares y Lineales con Optuna (`n_trials=30`, `TPESampler`, `MedianPruner`):** `XGBoost (Optuna)`, `LightGBM (Optuna)`, `CatBoost (Optuna)` y `ElasticNet (Optuna)` mediante *Direct-Horizon Conditioning*.
3. **Aprendizaje Profundo (*Deep Learning*):** `N-BEATS (NeuralForecast)` con `scaler_type='robust'`, `LSTM (Keras)` y `LSTM (PyTorch)` con salida vectorial *MIMO* y recorte de gradientes.

### Principios Metodológicos
* **Enfoque A Cero-Fuga:** Rezago causal `.shift(1)` en medias y desviaciones móviles, rezago de publicación del `IPC` (`14` días calendario), congelamiento causal de `TPM`/`IPC` al origen $T$, cota causal $t + s < T_{\text{train\_sub}}$ en *Direct-Horizon* y entrenamiento *MIMO* sobre diferencias de primer orden.
* **Intervalo de Confianza al 95% (Split Conformal):** Cuantiles empíricos por paso de horizonte $s$ calibrados sobre residuales absolutos fuera de muestra de *Walk-Forward CV* (evaluados con esquema *cross-conformal* para reportar `picp_95` y `winkler_score`).
* **Métricas Financieras:** Selección primaria por **`mae`** (desempate determinista por `rmse` y nombre canónico), acompañada de `mase`, `smape` (%), `directional_accuracy`, `bias`, `picp_95`, `winkler_score` y `winner_xai`.

---

## 🌐 Endpoints de la API (`backend/main.py`)

| Método y Ruta | Descripción |
| :--- | :--- |
| `GET /` | Verificación básica (`{"message": "AutoML Engine is running"}`). |
| `GET /health` | Healthcheck real: verifica lectura del CSV histórico, estado del watcher y escritura en disco (`200` / `503`). |
| `POST /api/data/append-manual` | Ingreso manual (`DD-MM-YYYY` y tasa), deduplicación y reentrenamiento para `?horizon=7..365`. |
| `POST /api/data/upload-file` | Carga segura de `.csv`, `.xlsx` o `.xls` (máx. `10 MB`, verificación de firma binaria y `TabRowSchema`). |
| `POST /api/data/import-cbf-excel` | Escaneo manual de la carpeta de descargas configurada (`TAB_DOWNLOADS_DIR` / `CBF_DOWNLOADS_DIR`). |
| `POST /api/data/sync-cbf-web` | Sincronización directa anti-SSRF con `cbf.cl` vía `httpx`. |
| `POST /api/automl/start` | Inicia el torneo AutoML en segundo plano de forma atómica (`?horizon=7..365`). |
| `GET /api/automl/status` | Consulta estado, EDA, scoreboard, intervalos y logs en $O(1)$ sin red externa (`?horizon=` opcional). |
| `GET /api/automl/history` | Retorna el historial de torneos (`automl_history.json`, hasta 200 entradas). |

> **Seguridad opcional:** Define `TAB_API_KEY` en entorno para exigir la cabecera `X-API-Key` en los endpoints mutantes `POST`. Configura `TAB_CORS_ORIGINS` para restringir orígenes permitidos.

---

## 📦 Requisitos y Dependencias

* **Sistema / Runtime:** Python `3.13+` (entorno virtual `venv`), Node.js `22+` y `npm` (para frontend), o Docker + Docker Compose.
* **Backend (`requirements.txt`):** FastAPI, Uvicorn, Pandas, NumPy, Scikit-Learn, Statsmodels, Prophet, XGBoost, LightGBM, CatBoost, TensorFlow, PyTorch, NeuralForecast, Optuna, HTTPX, Requests, Pydantic Settings, OpenPyXL, xlrd, BeautifulSoup4, Holidays.
* **Frontend (`frontend/package.json`):** React `19`, Vite `8`, Recharts `3`, Axios `1`, más Vitest, Testing Library, jsdom y ESLint para calidad.

---

## 🚀 Instalación y Ejecución

### Opción 1: Ejecución Simplificada en Windows (Recomendada para entorno local)
* **Iniciar Plataforma:** Haz doble clic en `Iniciar_TAB_AutoML.bat`. Levanta el Backend (`uvicorn backend.main:app --port 8000` con `PYTHONHASHSEED=42`), el Frontend (`http://localhost:5173`) y abre el navegador.
* **Detener Plataforma:** Haz doble clic en `Detener_TAB_AutoML.bat`. Verifica los nombres de proceso (`python.exe`/`uvicorn`/`node.exe`) en los puertos `8000` y `5173` y solicita cierre ordenado previo.

### Opción 2: Contenedores Docker (Backend + Frontend Nginx)
```bash
docker compose up --build
```
* **Backend (`Dockerfile.backend`):** Basado en `python:3.13-slim`, ejecuta bajo el usuario no privilegiado **`appuser`**, persiste los archivos mutables en el volumen **`/app/data`** (`TAB_DATA_DIR=/app/data`) e incluye `HEALTHCHECK` contra `/health`.
* **Frontend (`Dockerfile.frontend` + `frontend/nginx.conf`):** Compila en `node:22-alpine` y sirve estáticos con **Nginx** (`nginx:alpine`) con compresión `gzip`, proxy inverso `/api/` hacia `http://backend:8000/api/`, `client_max_body_size 20m` y cabeceras de seguridad (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
* **Acceso:** Frontend en `http://localhost:5173` y API en `http://localhost:8000`.

### Opción 3: Instalación y Ejecución Manual Paso a Paso
1. **Backend:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   $env:PYTHONHASHSEED = "42"
   .\venv\Scripts\uvicorn.exe backend.main:app --port 8000
   ```
2. **Frontend:**
   ```powershell
   npm --prefix frontend ci
   npm --prefix frontend run dev
   ```

### Opción 4: Ejecución Interactiva en Streamlit (Local y Streamlit Community Cloud)
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
* **Despliegue en la Nube (`https://proyeccion-tab-uf.streamlit.app/`):** Configurado mediante `app.py`, `.streamlit/config.toml` (`headless = true`, `maxUploadSize = 10`, XSRF activo), `packages.txt` (`libgomp1`), `requirements.txt` con soporte multi-versión Python (`3.11`, `3.12`, `3.13`) y wheels CPU ligeros en Linux (`torch==2.15.0+cpu`, `tensorflow-cpu==2.22.0`), carga perezosa real sin importar TensorFlow/PyTorch en perfiles ligeros, exclusión mutua multi-sesión (`_streamlit_pipeline_lock`), caché inmune a corridas degradadas y auditoría automatizada de 25 controles (`compliance_service.py`) para operar con estabilidad bajo `1 GB RAM`.

---

## 🧪 Pruebas Automatizadas, Cobertura y Linting

* **Backend rápido (sin Prophet/CmdStan en sandbox estándar):**
  ```powershell
  .\venv\Scripts\python.exe run_tests.py -k "not prophet"
  ```
* **Backend completo con cobertura (`.coveragerc` exige `fail_under = 80` sobre `backend`):**
  ```powershell
  .\venv\Scripts\python.exe run_tests.py --cov=backend --cov-report=term-missing
  # Equivalente directo con pytest --cov:
  .\venv\Scripts\python.exe -m pytest backend/tests --cov=backend --cov-report=term-missing
  ```
* **Frontend (pruebas unitarias, linting estricto y compilación):**
  ```powershell
  npm --prefix frontend test
  npm --prefix frontend run lint
  npm --prefix frontend run build
  ```

---

## 📁 Estructura del Proyecto

```text
Proyecto Proyección Tasa TAB/
├── Iniciar_TAB_AutoML.bat     # Arranque unificado en Windows (v3.1)
├── Detener_TAB_AutoML.bat     # Detención ordenada y segura por puerto/proceso (v3.1)
├── GEMINI.md                  # Reglas operativas, contratos y directrices de IA
├── README.md                  # Documentación técnica y manual de uso
├── CHANGELOG.md               # Registro histórico de versiones (Keep a Changelog + SemVer)
├── .coveragerc                # Configuración de cobertura (source=backend, fail_under=80)
├── docker-compose.yml         # Orquestación Backend + Frontend Nginx con /app/data
├── Dockerfile.backend         # Imagen Python 3.13-slim con usuario appuser y HEALTHCHECK
├── Dockerfile.frontend        # Build Node 22 + distribución Nginx
├── app.py                     # Aplicación interactiva Streamlit Cloud / Local + Auditoría
├── packages.txt               # Dependencias de sistema Linux para Streamlit Cloud (libgomp1)
├── .streamlit/config.toml     # Configuración segura headless para Streamlit Community Cloud
├── requirements.txt           # Dependencias Python pineadas (multi-Python + CPU Linux)
├── run_tests.py               # Ejecutor de pruebas en entorno aislado
├── backend/
│   ├── config.py              # Configuración 12-Factor (Settings) y logging con run_id
│   ├── main.py                # FastAPI app, lifespan, seguridad HTTP y endpoints
│   ├── automl/                # Orquestador Walk-Forward CV, Split Conformal y XAI
│   ├── data/                  # Ingesta local/web anti-SSRF y API exógena mindicador.cl
│   ├── eda/                   # Pruebas ADF, KPSS, ACF/PACF y correlaciones
│   ├── features/              # Ingeniería causal de rezagos y medias móviles
│   ├── models/                # 11 modelos ML/DL/Estadísticos + Naive (Benchmark)
│   ├── services/              # Servicios modulares (caché, pipeline, watcher)
│   ├── utils/                 # Escrituras atómicas, esquemas Pydantic y reproducibilidad
│   └── tests/                 # Suite automatizada Pytest
└── frontend/
    ├── nginx.conf             # Proxy /api/, gzip y cabeceras de seguridad
    └── src/                   # Componentes React, hooks, servicios, validadores y tests Vitest
```

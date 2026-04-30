# Tech Stack - Tasa TAB AutoML Engine (Especificaciones Detalladas)

## 1. Backend y Capa de API (Python Ecosystem)
*   **Intérprete:** Python 3.13 (Basado en la estructura del entorno virtual `venv`).
*   **Servidor Web:** **FastAPI 0.135+** con soporte completo para operaciones asíncronas (`asyncio`).
*   **Validación de Datos:** **Pydantic** para la definición de esquemas de entrada y salida, asegurando la integridad de los datos financieros en cada request.
*   **Middleware:** Configuración de **CORSMiddleware** para permitir la comunicación segura entre el frontend (React) y el backend, gestionando orígenes y métodos permitidos.
*   **Inferencia Asíncrona:** Implementación de `BackgroundTasks` para desacoplar el entrenamiento de modelos de la respuesta HTTP, permitiendo al usuario monitorear el progreso vía el endpoint `/api/automl/status`.

## 2. Motor de Inteligencia y Modelamiento (ML Pipeline)
El sistema implementa un pipeline de MLOps robusto para series temporales:
*   **Ingeniería de Características:** Uso intensivo de `pandas` para la creación de variables rezagadas (lags), promedios móviles exponenciales (EMA) y detección de estacionalidad mediante descomposición de series.
*   **Ecosistema AutoML:**
    *   **Boosting:** `XGBoost` y `LightGBM` configurados para manejar datos faltantes y relaciones no lineales.
    *   **Neural Forecasting:** Uso de `Neuralforecast` (arquitecturas tipo N-BEATS o NHITS) y `Keras/TensorFlow` para redes LSTM.
    *   **Optimización Bayesiana:** `Optuna` para la búsqueda eficiente de hiperparámetros en cada modelo del torneo.
*   **Validación Cruzada:** Implementación de técnicas de `TimeSeriesSplit` (Scikit-learn) para garantizar que los modelos se validen respetando la precedencia temporal de los datos.

## 3. Frontend y Capa de Presentación (Modern JS Stack)
*   **Núcleo:** **React 19.x** (Utilizando Functional Components y Hooks para la gestión de estado).
*   **Entorno de Desarrollo:** **Vite 8.x** con soporte para HMR (Hot Module Replacement) y compilación optimizada.
*   **Visualización:** **Recharts 3.x** para la renderización de gráficos SVG interactivos con soporte nativo para series temporales y bandas de confianza.
*   **Calidad de Código:** Configuración de **ESLint 9.x** para asegurar estándares de codificación consistentes en el frontend.

## 4. Gestión de Datos y Persistencia
*   **Fuentes de Datos:**
    *   **Primaria:** Archivo `Tasa TAB UF 360 .csv` (Histórico local).
    *   **Exógena:** Integración con APIs externas (vía `requests`) para capturar variables macroeconómicas.
*   **Persistencia de Resultados:** Gestión de `LATEST_RESULTS` en el scope global de FastAPI para acceso rápido, con capacidad de exportación a archivos CSV/Parquet para trazabilidad histórica.

## 5. Herramientas de Desarrollo y Entorno
*   **Gestión de Entorno:** Entornos virtuales de Python (`venv`) y `npm` para el frontend.
*   **Arquitectura de Directorios:** Estructura modular separada en `backend/` (subdividido por dominios: `data`, `eda`, `models`, `automl`) y `frontend/` (Vite-based).

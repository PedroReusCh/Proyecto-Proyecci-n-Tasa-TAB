# Instrucciones Operativas para el Asistente de IA (Tasa TAB AutoML Engine)

Este archivo define las reglas de negocio, directrices técnicas, convenciones de desarrollo y el registro permanente de cambios que el asistente de inteligencia artificial (Gemini/Antigravity) **debe leer, interiorizar y cumplir sin excepción** al operar, refactorizar, depurar o extender este repositorio.

---

## 📋 Reglas Críticas Universales

1.  **Idioma Exclusivo:** Toda asistencia, generación de código, comentarios en el código fuente, revisión de documentación y gestión de procesos del agente debe realizarse **exclusivamente en español**, de acuerdo a las necesidades del equipo financiero y de riesgo.
2.  **Verificación y Trazabilidad:** Antes de dar por finalizada cualquier tarea técnica:
    *   Verificar explícitamente si las librerías necesarias están instaladas en el entorno (`venv`) antes de proponer código ejecutable.
    *   Validar los cambios con herramientas como pruebas, linting y actualización de la documentación que corresponda (como `README.md` o bitácoras).
    *   Registrar cualquier cambio en el comportamiento esperado del sistema en este mismo archivo (`GEMINI.md`) en la sección correspondiente.
3.  **Tasa de Éxito de Pruebas Unitarias al 100% (Regla de Oro):** Toda suite de pruebas unitarias (`pytest`) del proyecto debe completarse obligatoriamente con una tasa de éxito del 100% (todas las pruebas en verde, cero fallos) antes de finalizar cualquier tarea técnica o confirmar cambios. Ninguna tarea se considerará completada o entregable si existe un solo test unitario roto, regresado o fallido en el repositorio.

---

## 📈 Especificaciones de MLOps y Modelamiento Financiero

Al modificar o proponer nuevos modelos en la suite de AutoML, la IA debe guiarse por los siguientes estándares financieros:

*   **Métrica de Selección Primaria (MAE) y Métricas Financieras Integrales:** El torneo evalúa los algoritmos priorizando la minimización del **`mae`** (Mean Absolute Error) en el split de testeo, con desempate determinista `(round(MAE, 8), round(RMSE, 8), model_name)` sobre *Walk-Forward CV*. Además, cada entrada del `scoreboard` y `winner_metrics` expone las métricas financieras `mae`, `rmse`, `mase` (error escalado respecto al Naive in-sample con guarda ante series constantes), `smape` (%), `directional_accuracy` (acierto direccional incluyendo `0.0 == 0.0`) y `bias` medio, junto con `picp_95` y `winkler_score` en `winner_metrics`.
*   **Baseline de Referencia (`Naive (Benchmark)`):** La competencia incluye al modelo de persistencia `Naive (Benchmark)` (`train_naive_persistence`, $\hat{y}_{T+k} = y_T$) junto a los 11 modelos predictivos para auditar si los algoritmos superan la persistencia trivial ($\text{MASE} < 1$).
*   **Interpretabilidad (XAI):** Favorecer modelos e implementaciones transparentes. Asegurar que las variables exógenas (TPM e IPC) se incorporen de forma clara para que los analistas puedan evaluar los coeficientes o importancias de características (*feature importances*) en `winner_xai` y `automl_history.json`.
*   **Seguridad de Escalamiento:** Al extender arquitecturas de aprendizaje profundo (como N-BEATS en `backend/models/advanced_dl.py`), la IA debe garantizar la robustez matemática ante entradas que no hayan sido normalizadas previamente, usando capas de escalamiento locales o normalizaciones adaptativas internas (`scaler_type='robust'`).
*   **Intervalo de Confianza al 95% (Split Conformal / Cuantiles Empíricos):** Los intervalos de predicción al 95% ($1 - \alpha = 0.95$) se calibran mediante **Split Conformal** con cuantiles empíricos por paso de horizonte $s$ sobre los residuales absolutos fuera de muestra $r_{k, s} = |y_{T_k + s} - \hat{y}_{T_k + s | T_k}|$ de *Walk-Forward CV*, agrupando pasos vecinos con tamaño muestral mínimo $n_s \ge 30$ (y validación *cross-conformal / leave-one-fold-out* para `picp_95` y `winkler_score`, objetivo $\text{PICP}_{95} \in [0.90, 0.98]$):
    $$\hat{q}_{0.95}(s) = \text{Quantile}_{\min\left(1,\; \frac{\lceil (n_s + 1)(0.95) \rceil}{n_s}\right)}\left(\{r_{k, j}\}\right), \quad [\max(0,\; \hat{y}_s - \hat{q}_{0.95}(s)),\; \hat{y}_s + \hat{q}_{0.95}(s)]$$

---

## ⚙️ Historial y Registro Permanente de Cambios (Base de Conocimiento de la IA)

Para evitar la regresión de características o sobreescribir funcionalidades optimizadas, la IA debe recordar que las siguientes capacidades de la versión **AutoML v3.0** están operativas y no deben alterarse a menos que se indique lo contrario:

1.  **Entrenamiento Multihilo Concurrente:** `orchestrator.py` utiliza `concurrent.futures.ThreadPoolExecutor` para entrenar los modelos de forma simultánea en lugar de secuencial, acelerando el ciclo del torneo local.
2.  **Caché Inteligente de Entradas:** En `backend/main.py` se calcula la firma de las variables e inputs para recuperar al instante proyecciones idénticas previas.
3.  **Múltiples Horizontes con Proyección Anual:** Soporte dinámico para proyecciones a horizontes de 7, 30, 90, 180 y 365 días hábiles (1 Año) con recalibración automática de splits en el backend.
4.  **Logs Progresivos en Tiempo Real:** El flujo del torneo se transmite mediante el endpoint `/api/automl/status` consumido de forma reactiva y visualizado en la consola de la interfaz.
5.  **Área de Intervalos en Gráfico:** Se incluye un sombreado azul estilo Bloomberg para las áreas de confianza del modelo ganador en Recharts.
6.  **Leaderboard Interactivo:** Controles tipo checkboxes en el Leaderboard para superponer múltiples proyecciones simultáneas sobre la curva real en el frontend.
7.  **Scripts Batch Windows Nativos:** Ejecución local a doble clic simplificada con `Iniciar_TAB_AutoML.bat` y detención completa de puertos con `Detener_TAB_AutoML.bat`.
8.  **Ingesta Interactiva de Datos (Doble Flujo):** Ingesta manual interactiva (Fecha y Tasa) y por arrastre/carga de archivos CSV/Excel, con deduplicación automática integrada que prioriza los registros nuevos en caso de conflicto de fechas en `backend/data/ingestion_manager.py`.
9.  **Auto-Detector en Segundo Plano (Watchdog de Descargas):** Hilo de ejecución backend demonio en FastAPI que escanea la carpeta de Descargas configurada cada 10 segundos para importar automáticamente los archivos históricos descargados desde la Chilean Benchmarks Facility (CBF) mediante control de firmas hash (`processed_downloads.json`).
10. **Sondeo Reactivo (Lightweight Polling):** El frontend realiza consultas reactivas en background cada 15 segundos (3 segundos si el estado es `running`) para capturar e ilustrar de forma instantánea cualquier actualización de las proyecciones y el leaderboard generada por el watchdog sin recargar la página.
11. **Competencia AutoML Ampliada (11 Modelos + `Naive (Benchmark)`, Optuna en Tabulares):** Incorporación de **CatBoost (Optuna)**, **ElasticNet (Optuna)**, **XGBoost (Optuna)**, **LightGBM (Optuna)**, **Theta Method** y **Naive (Benchmark)** junto con modelos estadísticos (`SARIMAX`, `Holt-Winters`, `Prophet`) y de aprendizaje profundo (`N-BEATS`, `LSTM Keras`, `LSTM PyTorch`).
12. **Animaciones e Interfaz Premium Glassmorphic:** Tarjeta lateral interactiva, zonas de arrastre con feedback visual dinámico y la animación "Auto-Corrección en Curso" pulsante en color ámbar financiero que alerta sobre el reentrenamiento en vivo de la suite en `frontend/src/App.css`.
13. **Ingesta Web Directa Multie-estrategia CBF:** Descarga directa de datos de tasas históricas desde el portal oficial de la CBF (`https://cbf.cl/chilean-benchmarks/datos-historicos/?lang=es`) evadiendo robustamente el error 403 Forbidden del WAF de Cloudflare/Nginx y validando tipos e integridad ZIP del archivo descargado.
14. **Scroll Inteligente de Terminal sin Foco Intrusivo:** Control dinámico de la propiedad `scrollTop` y `scrollHeight` en el contenedor `.live-terminal` del frontend para mantener el scroll visual al final de los logs sin forzar el desplazamiento de toda la ventana del navegador web (`scrollIntoView`), optimizando la ergonomía y UX de la plataforma.

# Instrucciones Operativas para el Asistente de IA (Tasa TAB AutoML Engine)

Este archivo define las reglas de negocio, directrices tÃ©cnicas, convenciones de desarrollo y el registro permanente de cambios que el asistente de inteligencia artificial (Gemini/Antigravity) **debe leer, interiorizar y cumplir sin excepciÃ³n** al operar, refactorizar, depurar o extender este repositorio.

---

## ðŸ“‹ Reglas CrÃ­ticas Universales

1.  **Idioma Exclusivo:** Toda asistencia, generaciÃ³n de cÃ³digo, comentarios en el cÃ³digo fuente, revisiÃ³n de documentaciÃ³n y gestiÃ³n de procesos del agente debe realizarse **exclusivamente en espaÃ±ol**, de acuerdo a las necesidades del equipo financiero y de riesgo.
2.  **VerificaciÃ³n y Trazabilidad:** Antes de dar por finalizada cualquier tarea tÃ©cnica:
    *   Verificar explÃ­citamente si las librerÃ­as necesarias estÃ¡n instaladas en el entorno (`venv`) antes de proponer cÃ³digo ejecutable.
    *   Validar los cambios con herramientas como pruebas, linting y actualizaciÃ³n de la documentaciÃ³n que corresponda (como `README.md` o bitÃ¡coras).
    *   Registrar cualquier cambio en el comportamiento esperado del sistema en este mismo archivo (`GEMINI.md`) en la secciÃ³n correspondiente.
3.  **Tasa de Ã‰xito de Pruebas Unitarias al 100% (Regla de Oro):** Toda suite de pruebas unitarias (`pytest`) del proyecto debe completarse obligatoriamente con una tasa de Ã©xito del 100% (todas las pruebas en verde, cero fallos) antes de finalizar cualquier tarea tÃ©cnica o confirmar cambios. Ninguna tarea se considerarÃ¡ completada o entregable si existe un solo test unitario roto, regresado o fallido en el repositorio.

---

## ðŸ“ˆ Especificaciones de MLOps y Modelamiento Financiero

Al modificar o proponer nuevos modelos en la suite de AutoML, la IA debe guiarse por los siguientes estÃ¡ndares financieros:

*   **MÃ©trica de SelecciÃ³n Primaria (MAE):** El torneo evalÃºa los algoritmos priorizando la minimizaciÃ³n del **MAE (Mean Absolute Error)** en el split de testeo. Evitar modificar la lÃ³gica de desempate en `orchestrator.py` a menos que sea solicitado explÃ­citamente.
*   **Interpretabilidad (XAI):** Favorecer modelos e implementaciones transparentes. Asegurar que las variables exÃ³genas (TPM e IPC) se incorporen de forma clara para que los analistas puedan evaluar los coeficientes o importancias de caracterÃ­sticas (*feature importances*).
*   **Seguridad de Escalamiento:** Al extender arquitecturas de aprendizaje profundo (como N-BEATS en `backend/models/advanced_dl.py`), la IA debe garantizar la robustez matemÃ¡tica ante entradas que no hayan sido normalizadas previamente, usando capas de escalamiento locales o normalizaciones adaptativas internas.
*   **Intervalo de Confianza (Cono de Incertidumbre):** El intervalo analÃ­tico al 95% de confianza debe propagarse uniformemente usando el MAE obtenido en test como dispersiÃ³n base:
    $$\text{Margen}_t = 1.96 \times \text{MAE} \times \sqrt{t + 1}$$

---

## âš?Historial y Registro Permanente de Cambios (Base de Conocimiento de la IA)

Para evitar la regresiÃ³n de caracterÃ­sticas o sobreescribir funcionalidades optimizadas, la IA debe recordar que las siguientes capacidades de la versiÃ³n **AutoML v3.0** estÃ¡n operativas y no deben alterarse a menos que se indique lo contrario:

1.  **Entrenamiento Multihilo Concurrente:** `orchestrator.py` utiliza `concurrent.futures.ThreadPoolExecutor` para entrenar los 8 modelos de forma simultÃ¡nea en lugar de secuencial, acelerando el ciclo del torneo local.
2.  **CachÃ© Inteligente de Entradas:** En `backend/main.py` se calcula un hash robusto de las variables e inputs para recuperar al instante proyecciones idÃ©nticas previas.
3.  **Múltiples Horizontes con Proyección Anual:** Soporte dinámico para proyecciones a horizontes de 7, 30, 90, 180 y ahora 365 días (1 Año) con recalibración automática de splits en el backend.
4.  **Logs Progresivos en Tiempo Real:** El flujo del torneo se transmite mediante el endpoint `/logs` consumido de forma reactiva y visualizado en la consola de la interfaz.
5.  **Área de Intervalos en Gráfico:** Se incluye un sombreado azul estilo Bloomberg para las áreas de confianza del modelo ganador en Recharts.
6.  **Leaderboard Interactivo:** Controles tipo checkboxes en el Leaderboard para superponer múltiples proyecciones simultáneas sobre la curva real en el frontend.
7.  **Scripts Batch Windows Nativos:** Ejecución local a doble clic simplificada con `Iniciar_TAB_AutoML.bat` y detención completa de puertos con `Detener_TAB_AutoML.bat`.
8.  **Ingesta Interactiva de Datos (Doble Flujo):** Ingesta manual interactiva (Fecha y Tasa) y por arrastre/carga de archivos CSV/Excel, con deduplicación automática integrada que prioriza los registros nuevos en caso de conflicto de fechas en `backend/data/ingestion_manager.py`.
9.  **Auto-Detector en Segundo Plano (Watchdog de Descargas):** Hilo de ejecución backend demonio en FastAPI que escanea la carpeta `C:\Users\preusc\Downloads` cada 10 segundos para importar automáticamente los archivos históricos descargados desde la Chilean Benchmarks Facility (CBF) mediante control de firmas hash (`processed_downloads.json`).
10. **Sondeo Reactivo (Lightweight Polling):** El frontend realiza consultas reactivas en background cada 15 segundos (3 segundos si el estado es `running`) para capturar e ilustrar de forma instantánea cualquier actualización de las proyecciones y el leaderboard generada por el watchdog sin recargar la página.
11. **Competencia AutoML Ampliada (11 Modelos con Optuna):** Incorporación de **CatBoost (Optuna)**, **ElasticNet (Optuna)**, y **Theta Method** con ajuste automático de hiperparámetros óptimos a través de Optuna para garantizar el ajuste y predicción con máxima precisión.
12. **Animaciones e Interfaz Premium Glassmorphic:** Tarjeta lateral interactiva, zonas de arrastre con feedback visual dinámico y la animación "Auto-Corrección en Curso" pulsante en color ámbar financiero que alerta sobre el reentrenamiento en vivo de la suite en `frontend/src/App.css`.
13. **Ingesta Web Directa Multie-estrategia CBF:** Descarga directa de datos de tasas históricas desde el portal oficial de la CBF (`https://cbf.cl/chilean-benchmarks/datos-historicos/?lang=es`) evadiendo robustamente el error 403 Forbidden del WAF de Cloudflare/Nginx. Utiliza un esquema secuencial de caídas progresivas de headers mediante `curl.exe` y validación de tipos del archivo descargado, cerrando el flujo con reentrenamiento AutoML instantáneo y 100% libre de fricción para el usuario.
14. **Scroll Inteligente de Terminal sin Foco Intrusivo:** Control dinámico de la propiedad `scrollTop` y `scrollHeight` en el contenedor `.live-terminal` del frontend para mantener el scroll visual al final de los logs sin forzar el desplazamiento de toda la ventana del navegador web (`scrollIntoView`), optimizando la ergonomía y UX de la plataforma.
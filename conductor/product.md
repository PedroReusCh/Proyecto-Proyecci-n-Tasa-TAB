# Initial Concept
Desarrollo de un motor de Machine Learning especializado en la proyección de la Tasa Activa Bancaria (TAB) a 360 días. El sistema automatiza el ciclo de vida completo de un modelo de datos (MLOps): desde la extracción de variables macroeconómicas hasta la selección del modelo óptimo mediante un torneo competitivo de algoritmos.

# Tasa TAB AutoML Engine - Guía de Producto (Detallada)

## Visión del Producto
El **Tasa TAB AutoML Engine** aspira a ser la "fuente única de verdad" para las proyecciones de tasas en la organización. El flujo de trabajo está diseñado para ser autónomo:
1.  **Ingesta Inteligente:** Captura datos históricos y variables exógenas de APIs financieras.
2.  **Diagnóstico Automático (EDA):** Identifica estacionalidad, tendencias y quiebres estructurales.
3.  **Ingeniería de Características:** Genera automáticamente lags, medias móviles y transformaciones de Fourier.
4.  **Torneo AutoML:** Enfrenta a múltiples arquitecturas (estadísticas, boosting y redes neuronales) bajo las mismas condiciones de prueba.
5.  **Exposición de Resultados:** Entrega proyecciones validadas mediante una interfaz React moderna y una API REST de alto rendimiento.

## Público Objetivo
*   **Analistas Financieros y de Riesgo:** Utilizarán la herramienta para realizar simulaciones de escenarios y proyecciones de flujo de caja. Su interés principal radica en la estabilidad de la predicción y en los reportes de validación que respaldan la cifra proyectada.
*   **Operadores de Mesa de Dinero / Traders:** Usuarios que consumirán la información a través de la API o el dashboard para detectar discrepancias entre la tasa de mercado y la proyectada, permitiendo una ejecución de swaps y coberturas más informada.
*   **Equipos de Data Science y Modelamiento:** Actuarán como supervisores del motor. Utilizarán los resultados del torneo AutoML como un punto de partida para desarrollar modelos personalizados o ajustar los hiperparámetros de los modelos existentes en el sistema.

## Funcionalidades Clave y Especificaciones Técnicas
*   **Pipeline de Ingesta y Feature Engineering:**
    *   Soporte para múltiples fuentes: Archivos CSV locales y consumo de APIs de mercados financieros.
    *   Generación automática de variables derivadas (Lags de 1 a 30 días, rolling statistics, indicadores de volatilidad).
*   **Torneo AutoML (Model Tournament Engine):**
    *   **Modelos Estadísticos:** Implementación de Prophet y modelos ARIMAX para capturar estacionalidad.
    *   **Gradient Boosting:** Uso de XGBoost y LightGBM para capturar relaciones no lineales y efectos de variables exógenas.
    *   **Deep Learning:** Redes LSTM (Long Short-Term Memory) para capturar dependencias secuenciales a largo plazo.
*   **Generación de Reportes e Insights:**
    *   Exportación de resultados en PDF/HTML con gráficos de importancia de variables y métricas de error (MAE, RMSE, MAPE).
    *   Dashboard interactivo en React para la visualización de series temporales y comparación de modelos.
*   **Sistema de Inferencia y Alertas:**
    *   API REST desarrollada en FastAPI con endpoints documentados en Swagger.
    *   Lógica de alertas que notifica desviaciones significativas (Outliers) respecto al comportamiento histórico.

## Prioridades Estratégicas y Atributos de Calidad
*   **Precisión de Grado Financiero:** El motor prioriza la minimización del MAE (Mean Absolute Error), buscando proyecciones que se ajusten estrechamente al comportamiento real de la Tasa TAB.
*   **Transparencia e Interpretabilidad (XAI):** No basta con el "qué", sino el "por qué". El sistema debe proporcionar indicadores de importancia de variables para que el analista comprenda qué factores macroeconómicos están impulsando la proyección.
*   **Resiliencia On-premise:** El software está diseñado para operar en servidores internos, con una gestión eficiente de memoria y procesos en segundo plano (Background Tasks) para no bloquear la interfaz de usuario durante entrenamientos pesados.

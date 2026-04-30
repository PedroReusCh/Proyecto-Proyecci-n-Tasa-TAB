# Product Guidelines - Tasa TAB AutoML Engine (Especificaciones Detalladas)

## 1. Estándares de Comunicación y Prosa Técnica
El sistema debe mantener una jerarquía de información clara, utilizando un lenguaje que equilibre la rigurosidad financiera con la claridad operativa:
*   **Nomenclatura Estándar:** Todas las variables deben seguir una convención estricta. Las tasas se expresan siempre con 4 decimales (ej: 5.4231%) y las fechas en formato ISO 8601 o local extendido (ej: 30 de abril, 2026).
*   **Reportes de Auditoría:** La prosa en los reportes generados debe ser objetiva. En lugar de "El modelo parece bueno", se utilizará "El modelo XGBoost presenta un MAE de 0.12, situándose un 15% por debajo del promedio histórico de error".
*   **Glosario de Términos:** El sistema contará con tooltips informativos para términos como "Backtesting", "Outliers", "Feature Importance" y "Lags", asegurando que el tono didáctico esté siempre a un click de distancia.

## 2. Arquitectura de Información y UX (Diseño de Interfaz)
La interfaz se dividirá en zonas funcionales fijas para minimizar la curva de aprendizaje de los expertos:
*   **Panel de Control Lateral (Sidebar):** Navegación estructural (Dashboard, EDA, Torneo, Alertas, Configuración).
*   **Área de Trabajo Central (Canvas):** Espacio denso para gráficos de series temporales. Debe permitir la superposición de múltiples curvas (Real vs. Proyectado vs. Modelos Alternativos).
*   **Barra de Estado MLOps (Footer):** Información en tiempo real sobre la salud del backend: "Último entrenamiento: hace 2 horas | Estado: Sincronizado | RAM Backend: 1.2GB".
*   **Consola de Logs:** Un panel desplegable para analistas avanzados que muestra los logs de entrenamiento en tiempo real, reforzando la transparencia del proceso.

## 3. Guía de Estilo Visual (Branding y UI)
*   **Paleta de Colores (Terminal Financiera):**
    *   **Fondo Principal:** `#0B0E14` (Deep Space Blue/Black).
    *   **Texto Principal:** `#E1E4E8` (Light Grey para legibilidad).
    *   **Acentos de Datos:** `#00D1FF` (Cyan para proyecciones), `#FFAB00` (Amber para variables exógenas).
    *   **Semántica de Riesgo:** `#FF5252` (Rojo Crítico), `#FBBC04` (Amarillo Alerta), `#4CAF50` (Verde Óptimo).
*   **Tipografía:** 
    *   Cuerpo: Sans-serif moderna (ej: Inter o Roboto) para lectura general.
    *   Datos y Cifras: **Monospaced** (ej: JetBrains Mono o SF Mono) para asegurar que los números se alineen perfectamente en tablas y reportes, facilitando la comparación visual.

## 4. Protocolo de Visualización de Incertidumbre y Métricas
No se permite mostrar proyecciones aisladas. Cada dato proyectado debe ir acompañado de su "contexto de error":
*   **Visualización de Bandas:** Las áreas de incertidumbre (shading) deben tener una opacidad del 15% del color de la línea principal para no ensuciar el gráfico.
*   **Cuadro de Mandos de Métricas (Scorecard):** Cada modelo seleccionado por el AutoML debe mostrar un cuadro con:
    *   **MAE / RMSE:** Para magnitud del error.
    *   **MAPE:** Para error porcentual.
    *   **DA (Directional Accuracy):** Porcentaje de veces que el modelo acertó la dirección del movimiento (subida/bajada), crítico para traders.
*   **Alertas Predictivas:** Si la incertidumbre (ancho de la banda) supera un umbral predefinido (ej: > 10% de la tasa actual), el sistema debe disparar una "Alerta de Baja Fiabilidad" visualmente destacada.

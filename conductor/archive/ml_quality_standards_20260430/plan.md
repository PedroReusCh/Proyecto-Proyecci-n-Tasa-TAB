# Implementation Plan: Implementar estándares de calidad ML

Este plan sigue el flujo de trabajo de TDD con una meta de cobertura del 100%.

## Fase 1: Validación y Reproducibilidad

### Tarea 1: Esquemas de Validación de Datos
- [x] **Task: Implementar validación Pydantic para ingesta de datos** [8764c92]
    - [x] Escribir tests que validen el rechazo de CSVs con columnas faltantes o tipos incorrectos.
    - [x] Implementar modelos Pydantic para `Tasa TAB` y `Variables Exógenas`.
    - [x] Integrar validación en `backend/data/ingestion.py`.
    - [x] Verificar cobertura del 100% en el módulo de validación.

### Tarea 2: Control de Semillas Aleatorias
- [x] **Task: Centralizar gestión de semillas para reproducibilidad** [d07a005]
    - [x] Escribir tests que verifiquen que dos llamadas consecutivas a generadores aleatorios producen el mismo resultado tras fijar la semilla.
    - [x] Crear módulo `backend/utils/reproducibility.py` que fije semillas para `random`, `numpy`, `tensorflow` y `torch`.
    - [x] Invocación de la semilla global al inicio de `execute_pipeline` en `backend/main.py`.
    - [x] Verificar cobertura del 100%.

- [x] **Task: Conductor - User Manual Verification 'Fase 1: Validación y Reproducibilidad' (Protocol in workflow.md)** [1cb9f2e]

## Fase 2: Versionado y Rendimiento

### Tarea 3: Registro de Métricas y Parámetros
- [x] **Task: Implementar sistema de logging de torneos AutoML** [18623d8]
    - [x] Escribir tests para la persistencia de resultados del torneo.
    - [x] Modificar `backend/automl/orchestrator.py` para guardar un log JSON por cada ejecución con: `timestamp`, `model_name`, `params`, `metrics (MAE, RMSE)`.
    - [x] Asegurar que el frontend pueda consultar este historial si es necesario.
    - [x] Verificar cobertura del 100%.

### Tarea 4: Límites de Tiempo (Timeouts)
- [x] **Task: Implementar control de tiempo en el torneo competitivo** [e917b5a]
    - [x] Escribir tests que verifiquen la interrupción de un entrenamiento si supera el límite de tiempo.
    - [x] Añadir configuración de `timeout` en el orquestador de AutoML.
    - [x] Integrar lógica de cancelación en los loops de entrenamiento de modelos pesados (Deep Learning).
    - [x] Verificar cobertura del 100%.

- [x] **Task: Conductor - User Manual Verification 'Fase 2: Versionado y Rendimiento' (Protocol in workflow.md)** [b6edd9f]

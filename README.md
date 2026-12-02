# Proyecto Proyección Tasa TAB (Tasa TAB AutoML Engine v3.0)

El **Tasa TAB AutoML Engine** es un motor de Machine Learning de grado financiero diseñado para automatizar y optimizar la proyección de la Tasa Activa Bancaria (TAB) a 360 días y horizontes dinámicos. 

Este sistema de MLOps integra la recolección automática de datos de series temporales, variables macroeconómicas exógenas (como la TPM y el IPC), ingeniería de características y un torneo de modelos competitivo y concurrente (AutoML) que evalúa y selecciona de manera óptima el mejor algoritmo predictivo para los analistas financieros y de riesgo.

---

## 🏗️ Arquitectura y Tecnologías

La plataforma está construida utilizando un desacoplamiento moderno de servicios locales:

*   **Backend (FastAPI & ML Stack):** 
    *   **FastAPI:** API de alto rendimiento con procesamiento asíncrono.
    *   **Machine Learning:** Stack completo de Data Science que evalúa simultáneamente 8 modelos competitivos: ARIMA, Prophet, Holt-Winters, XGBoost, LightGBM, Redes Neuronales Keras (LSTM/GRU), N-BEATS (PyTorch) y Random Forest.
    *   **Concurrencia:** Utiliza `ThreadPoolExecutor` para paralelizar el entrenamiento reduciendo a la mitad los tiempos de respuesta.
    *   **Caché:** Hash de entradas de datos históricos y parámetros para servir resultados instantáneos (0 ms) ante consultas repetidas.
*   **Frontend (React, Vite & Recharts):**
    *   **Vite & React:** Interfaz SPA ágil, responsiva y con estética financiera moderna (Bloomberg-style).
    *   **Recharts:** Visualización interactiva multicurva y renderizado transparente de cono de incertidumbre (intervalos de confianza).
    *   **Reactive Logs:** Consola virtual en tiempo real que transmite la progresión y los logs del backend a través de endpoints asíncronos.

---

## ⚡ Características Destacadas de la Versión v3.0

1.  **Entrenamiento Concurrente:** Los modelos del torneo se ejecutan de manera simultánea, minimizando los tiempos de procesamiento locales.
2.  **Caché Inteligente de Entradas:** Si las variables del dataset histórico (TAB, TPM, IPC) no han cambiado, el motor omite el entrenamiento y devuelve el análisis almacenado al instante.
3.  **Horizontes Flexibles:** Permite proyecciones dinámicas a **7 días (Corto Plazo), 30 días (Mensual), 90 días (Trimestral) y 180 días (Semestral)** con división temporal adaptativa.
4.  **Intervalo de Confianza Analítico (95%):** Cono de incertidumbre calculado a partir del MAE del modelo en la fase de testeo:
    $$\text{Margen}_t = 1.96 \times \text{MAE} \times \sqrt{t + 1}$$
5.  **Leaderboard Multimodelo:** Tabla interactiva que califica a los algoritmos según su MAE en test e incluye checkboxes para superponer y contrastar múltiples proyecciones en el gráfico principal.
6.  **Monitoreo Reactivo:** Consola estilizada con auto-scroll en la interfaz para seguir la progresión paso a paso de los procesos de entrenamiento.

---

## 🚀 Construcción y Ejecución

Selecciona la opción de despliegue que mejor se adapte a tu entorno de trabajo:

### Opción 1: Ejecución Simplificada en Windows (Recomendada / Cero Fricción)
Ideal para entornos corporativos o locales con restricciones donde no se dispone de permisos de administrador ni de Docker:
*   **Iniciar Servidores:** Haz doble clic en el archivo [Iniciar_TAB_AutoML.bat](file:///C:/Users/preusc/Documents/Proyecto%20Proyección%20Tasa%20TAB/Iniciar_TAB_AutoML.bat) en el directorio raíz. Iniciará concurrentemente el Backend en el puerto `8000`, el Frontend en el puerto `5173` y desplegará la plataforma directamente en tu navegador web.
*   **Detener Servidores:** Haz doble clic en el archivo [Detener_TAB_AutoML.bat](file:///C:/Users/preusc/Documents/Proyecto%20Proyección%20Tasa%20TAB/Detener_TAB_AutoML.bat) en la raíz. Buscará y finalizará limpiamente todos los procesos de NodeJS y Python que estén escuchando en los puertos de la plataforma.

### Opción 2: Vía Docker (Recomendado con permisos de administrador)
Si cuentas con Docker instalado y privilegios en el host, levanta los servicios integrados:
```bash
docker-compose up --build
```
*   El **Frontend** interactivo estará disponible en: `http://localhost:5173`
*   La **API del Backend** estará disponible en: `http://localhost:8000`

### Opción 3: Desarrollo Local Manual
Si deseas levantar los servidores de manera aislada y depurar en consola:
*   **Para el Backend (FastAPI):**
    ```bash
    cd backend
    pip install -r ../requirements.txt
    uvicorn main:app --port 8000 --reload
    ```
*   **Para el Frontend (React):**
    ```bash
    cd frontend
    npm install
    npm run dev
    ```

---

## 📁 Estructura del Proyecto

```text
Proyecto Proyección Tasa TAB/
├── Iniciar_TAB_AutoML.bat    # Script de arranque en Windows (Un clic)
├── Detener_TAB_AutoML.bat    # Script de apagado en Windows (Un clic)
├── GEMINI.md                 # Directrices e instrucciones para el Asistente de IA
├── README.md                 # Manual técnico del usuario y desarrollador (Este archivo)
├── docker-compose.yml        # Orquestación de contenedores
├── requirements.txt          # Dependencias de Python
├── backend/                  # Código del Servidor FastAPI y modelos de ML
│   ├── main.py               # API REST y endpoints principales
│   ├── automl/               # Motor del torneo competitivo (orchestrator.py)
│   └── models/               # Clases y envoltorios de algoritmos (N-BEATS, LSTM, etc.)
└── frontend/                 # Código de la aplicación de usuario en React + Vite
    ├── src/                  # Componentes y lógica de App.jsx
    └── package.json          # Dependencias de npm
```

---

## 📈 Métricas de Evaluación
El motor evalúa a los candidatos priorizando estrictamente la minimización del **MAE (Mean Absolute Error)** en la muestra de prueba (*test split*), garantizando así desviaciones realistas y coherentes con la volatilidad diaria de los instrumentos financieros de renta fija y tasas bancarias chilenas.

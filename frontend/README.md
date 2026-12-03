# Interfaz Web — Tasa TAB - Motor AutoML v3.0

Aplicación web desarrollada con **React 19**, **Vite 8** y **Recharts** para visualizar pronósticos de la Tasa TAB UF 360, ejecutar torneos AutoML multihilo, auditar análisis exploratorio (EDA) e ingestar series históricas de manera manual, por archivo o sincronizada desde la Chilean Benchmarks Facility (CBF).

---

## Arquitectura Modular

El código fuente reside en `frontend/src/` y se organiza por responsabilidades claras:

- `src/main.jsx`: Punto de entrada que inicializa la aplicación y envuelve `<App />` con `<ErrorBoundary>`.
- `src/App.jsx`: Orquestador principal de estado ligero que coordina el horizonte de proyección activo (`7`, `30`, `90`, `180` o `365` días hábiles), la selección comparativa de modelos, los indicadores de carga independientes y la composición de paneles.
- `src/components/`:
  - `HeaderControls.jsx`: Cabecera con título del sistema, selector accesible de horizonte, insignia de estado (`idle`, `running`, `completed`, `error`) y botón de disparo del torneo.
  - `ForecastChart.jsx`: Gráfico interactivo basado en `ComposedChart` de Recharts que muestra la serie real, la proyección del modelo ganador, el área sombreada del intervalo conformal al 95 % y las curvas de modelos comparativos.
  - `IngestPanel.jsx`: Centro de ingesta con formulario manual, zona de carga por arrastre o teclado (`.csv`, `.xlsx`, `.xls`), escaneo de carpeta de descargas del servidor y sincronización web directa con CBF.
  - `EdaPanel.jsx`: Visualización de estacionariedad (Dickey-Fuller), `p-value` ponderado y correlaciones lineales con variables exógenas (`TPM`, `IPC`).
  - `LeaderboardPanel.jsx`: Tabla comparativa de algoritmos con controles de selección para superponer proyecciones en el gráfico principal.
  - `LiveTerminal.jsx`: Consola de logs en vivo con desplazamiento automático inteligente (solo acompaña el final cuando el usuario permanece a `<= 24 px` del borde inferior).
  - `ErrorBoundary.jsx`: Límite de error global en español que captura excepciones de renderizado y ofrece recarga segura de la vista.
- `src/hooks/`:
  - `useAutoMLPolling.js`: Hook personalizado de sondeo reactivo (`3000 ms` durante `running` y `15000 ms` en el resto de estados) con cancelación por petición y control de visibilidad de pestaña.
- `src/services/`:
  - `apiClient.js`: Cliente HTTP Axios centralizado con configuración de URL base y timeout por defecto de `15000 ms`.
  - `automlService.js`: Capa de acceso a endpoints (`/automl/status`, `/automl/start`, `/data/append-manual`, `/data/upload-file`, `/data/import-cbf-excel`, `/data/sync-cbf-web`), propagación de `horizon` y timeout extendido de `60000 ms` para carga de archivos y sincronización web CBF.
- `src/constants/`:
  - `models.js`: Mapa canónico `MODEL_COLORS` para los 11 modelos predictivos y `Naive (Benchmark)`, junto con `getModelColor` para normalización de alias históricos y paleta de respaldo determinista.
- `src/utils/`:
  - `normalizers.js`: Funciones `normalizeStatusPayload`, `formatMetric` y `reconcileActiveModels` para sanear payloads parciales, evitar excepciones de formato y limpiar selecciones huérfanas.
  - `validators.js`: Reglas de validación en cliente (`validateCalendarDate`, `validateTasaTab`, `validateManualRecord`, `validateUploadFile`) alineadas con los esquemas del backend.
- `src/__tests__/`: Suite de pruebas automatizadas con **Vitest** y **React Testing Library** en entorno `jsdom`.

---

## Variables de Entorno y Configuración de Proxy

### Variable `VITE_API_URL`

El cliente HTTP en `src/services/apiClient.js` lee `import.meta.env.VITE_API_URL` y utiliza **`/api`** como valor de respaldo por defecto:

```js
baseURL: import.meta.env.VITE_API_URL || '/api'
```

- Si el frontend se ejecuta detrás del proxy de desarrollo de Vite o del proxy inverso de Nginx en Docker, no es necesario configurar una URL absoluta.
- Si se despliega en un dominio separado, definir `VITE_API_URL` durante la construcción (por ejemplo, `VITE_API_URL=https://api.ejemplo.cl/api`).

### Proxy de Desarrollo (`vite.config.js`)

En desarrollo local, `frontend/vite.config.js` redirige automáticamente las peticiones hacia `/api` al backend FastAPI local:

- Origen: `/api`
- Destino: `http://localhost:8000` (`changeOrigin: true`)

### Proxy y Seguridad en Producción (`nginx.conf`)

Para despliegue en contenedor (`Dockerfile.frontend`), `frontend/nginx.conf` configura:

- Enrutamiento SPA mediante `try_files $uri $uri/ /index.html;`.
- Proxy inverso de `/api/` hacia `http://backend:8000/api/` con timeouts de lectura/envío de `120s` y límite `client_max_body_size 20m`.
- Compresión `gzip`, caché inmutable para `/assets/` y cabeceras de seguridad (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`).

---

## Estándares Implementados

- **Manejo seguro de errores:** `ErrorBoundary` global en español, alertas visibles ante fallos HTTP o de conectividad (`networkError`), bloqueo mutuo de acciones concurrentes y normalización defensiva (`formatMetric` devuelve `'—'` ante `null`, `undefined`, `NaN` o `Infinity`).
- **Sondeo resiliente (`useAutoMLPolling`):** Temporizador único recursivo (`setTimeout`), cancelación de peticiones obsoletas con `AbortController`, identificador monotónico de solicitud contra respuestas fuera de orden, deduplicación por firma de estado y pausa automática mediante `visibilitychange` cuando `document.hidden` es verdadero.
- **Validación estricta en frontera:** Comprobación previa en cliente de fechas calendario reales (`YYYY-MM-DD`), tasa TAB finita en rango `[0, 100]` % y archivos permitidos (`.csv`, `.xlsx`, `.xls`) con límite máximo de `10 MB`, evitando envíos inválidos al servidor.
- **Accesibilidad (WCAG 2.1 AA):** Atributo `<html lang="es">`, asociación explícita `<label htmlFor="selectHorizon">`, zona de carga de archivos operable por teclado (`role="button"`, `tabIndex={0}`, `Enter` y `Espacio`) con `useRef` sin acceso imperativo por `document.getElementById`, etiquetas `aria-label` en controles de tabla, regiones `role="alert"` / `role="log"` con `aria-live="polite"`, contraste `--text-muted: #94a3b8` (>= 4.5:1) y foco visible (`:focus-visible`).
- **Higiene estática:** Configuración `eslint.config.js` sin errores ni advertencias, cero directivas de supresión en `src/` y definición explícita de globales de Vitest para `src/__tests__/**/*.{js,jsx}` y `**/*.test.{js,jsx}`.

---

## Comandos Disponibles

Ejecutar dentro de `frontend/` (o anteponiendo `npm --prefix frontend` desde la raíz del proyecto):

| Comando | Descripción |
| :--- | :--- |
| `npm run dev` | Inicia el servidor de desarrollo Vite con recarga en caliente y proxy `/api` hacia `http://localhost:8000`. |
| `npm run build` | Compila el artefacto optimizado de producción en `frontend/dist/`. |
| `npm run lint` | Ejecuta ESLint sobre todo el módulo con tolerancia cero a errores o advertencias. |
| `npm test` | Ejecuta la suite completa de pruebas unitarias e integración una sola vez con Vitest (`vitest run`). |
| `npm run test:watch` | Inicia Vitest en modo observador interactivo para desarrollo continuo. |

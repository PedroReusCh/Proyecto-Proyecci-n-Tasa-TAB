from contextlib import asynccontextmanager
from fastapi import FastAPI, BackgroundTasks, UploadFile, File, HTTPException, Query, Depends, Header, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
import copy
import hashlib
import hmac
import json
import logging
import math
import tempfile
import pandas as pd
import threading
import time
import uuid

import sys
import os

# Asegurar que el directorio raíz del proyecto esté en sys.path como paquete único 'backend.*'
backend_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(backend_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)
if backend_dir not in sys.path:
    sys.path.append(backend_dir)

from backend.data.ingestion import get_tab_data
from backend.data.external_api import get_exogenous_data
from backend.eda.exploratory import run_eda
from backend.features.engineering import build_features
from backend.automl.orchestrator import run_automl_tournament, get_tournament_history
from backend.utils.reproducibility import set_global_seed
from backend.data.ingestion_manager import (
    append_and_deduplicate,
    parse_cbf_excel,
    check_and_import_local_downloads,
    sync_cbf_historical_data_from_web,
    validate_tab_dataframe,
)
from backend.utils.file_io import atomic_write_json, backup_corrupt_file
from backend.utils.schemas import (
    HistoryEntry,
    IngestResponse,
    ManualRecord,
    RootResponse,
    StartResponse,
    StatusResponse,
    SyncWebResponse,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
UPLOAD_CHUNK_SIZE = 64 * 1024        # 64 KB
ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls"}
DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
PIPELINE_VERSION = "v2.0"

logger = logging.getLogger(__name__)


def get_cors_origins() -> list[str]:
    """Lee TAB_CORS_ORIGINS (coma-separado) desde el entorno con fallback seguro a localhost."""
    raw = os.environ.get("TAB_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip() and origin.strip() != "*"]
    return origins or list(DEFAULT_CORS_ORIGINS)


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Dependencia opcional de autenticación por X-API-Key (desactivada si TAB_API_KEY está vacía)."""
    expected_key = (os.environ.get("TAB_API_KEY") or "").strip()
    if not expected_key:
        return
    if x_api_key is None or not x_api_key.strip():
        raise HTTPException(
            status_code=401,
            detail="Autenticación requerida: falta la cabecera X-API-Key.",
        )
    if not hmac.compare_digest(x_api_key.encode("utf-8"), expected_key.encode("utf-8")):
        raise HTTPException(
            status_code=403,
            detail="Acceso denegado: clave X-API-Key inválida.",
        )


def _safe_server_error_response(context: str, exc: Exception) -> JSONResponse:
    """Registra el error completo internamente y retorna HTTP 500 con error_id sin filtrar detalles."""
    error_id = uuid.uuid4().hex[:12]
    logger.exception("Error interno [%s] en %s: %s", error_id, context, exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"Error interno del servidor al procesar la solicitud (error_id: {error_id}).",
            "error_id": error_id,
        },
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestiona el ciclo de vida de la aplicación y el apagado ordenado del watcher."""
    stop_event = threading.Event()
    watcher_thread = None
    enabled = os.environ.get("ENABLE_BACKGROUND_WATCHER", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    app.state.watcher_stop_event = stop_event
    app.state.watcher_thread = None
    if enabled:
        watcher_thread = start_background_watcher(stop_event=stop_event)
        app.state.watcher_thread = watcher_thread
    try:
        yield
    finally:
        stop_event.set()
        if watcher_thread is not None and watcher_thread.is_alive():
            watcher_thread.join(timeout=5)


app = FastAPI(
    title="Tasa TAB AutoML Engine",
    description="Motor de Machine Learning para estimación temporal de Tasa Activa Bancaria.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)


def _sanitize_json_value(obj: Any) -> Any:
    """Convierte floats no finitos (NaN/Inf) a texto para evitar errores de serialización JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    safe_errors = _sanitize_json_value(jsonable_encoder(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return _safe_server_error_response(f"{request.method} {request.url.path}", exc)


# Ruta del archivo de caché persistente en disco
CACHE_FILE_PATH = os.path.join(project_root, "automl_results_cache.json")


class PipelineStateManager:
    """Gestor de estado en memoria sincronizado mediante RLock para el pipeline AutoML."""

    def __init__(self) -> None:
        self._state_lock = threading.RLock()
        self._state = {
            "status": "idle",
            "eda": None,
            "automl": None,
            "logs": [],
            "cache_signature": None,
            "exogenous_degraded": False,
            "active_horizon": 30,
        }
        self._data_signature_base: Optional[str] = None
        self._cache_invalidated: bool = False
        self.retrain_pending: bool = False
        self.pending_horizon: Optional[int] = None

    def get_status_snapshot(self) -> dict:
        with self._state_lock:
            return copy.deepcopy(self._state)

    def get_status_value(self) -> str:
        with self._state_lock:
            return self._state["status"]

    def get_active_horizon(self) -> int:
        with self._state_lock:
            return int(self._state.get("active_horizon", 30))

    def set_active_horizon(self, horizon: int) -> None:
        with self._state_lock:
            self._state["active_horizon"] = int(horizon)

    def get_data_signature_base(self) -> Optional[str]:
        with self._state_lock:
            return self._data_signature_base

    def set_data_signature_base(self, signature: Optional[str]) -> None:
        with self._state_lock:
            self._data_signature_base = signature
            if signature is not None:
                self._cache_invalidated = False

    def is_cache_invalidated(self) -> bool:
        with self._state_lock:
            return self._cache_invalidated

    def invalidate_cache(self) -> None:
        with self._state_lock:
            self._state["cache_signature"] = None
            self._data_signature_base = None
            self._cache_invalidated = True

    def add_log(self, formatted_msg: str) -> None:
        with self._state_lock:
            self._state["logs"].append(formatted_msg)

    def try_start_run(self, horizon: int) -> bool:
        with self._state_lock:
            if self._state["status"] == "running":
                return False
            self._state["status"] = "running"
            self._state["active_horizon"] = int(horizon)
            self._state["logs"] = []
            self.retrain_pending = False
            self.pending_horizon = None
            return True

    def schedule_or_mark_retrain(self, horizon: int) -> bool:
        with self._state_lock:
            if self._state["status"] == "running":
                self.retrain_pending = True
                self.pending_horizon = int(horizon)
                return False
            self._state["status"] = "running"
            self._state["active_horizon"] = int(horizon)
            self._state["logs"] = []
            self.retrain_pending = False
            self.pending_horizon = None
            return True

    def consume_pending_retrain(self) -> Optional[int]:
        with self._state_lock:
            if self.retrain_pending:
                next_horizon = (
                    self.pending_horizon
                    if self.pending_horizon is not None
                    else self._state["active_horizon"]
                )
                self.retrain_pending = False
                self.pending_horizon = None
                self._state["status"] = "running"
                self._state["active_horizon"] = int(next_horizon)
                self._state["logs"] = []
                return int(next_horizon)
            return None

    def set_running(self, horizon: int, reset_logs: bool = False) -> None:
        with self._state_lock:
            self._state["status"] = "running"
            self._state["active_horizon"] = int(horizon)
            if reset_logs:
                self._state["logs"] = []

    def set_eda(self, eda_report: dict) -> None:
        with self._state_lock:
            self._state["eda"] = copy.deepcopy(eda_report)

    def set_completed(self, eda: dict, automl: dict, cache_signature: str, horizon: int) -> None:
        with self._state_lock:
            self._state["eda"] = copy.deepcopy(eda)
            self._state["automl"] = copy.deepcopy(automl)
            self._state["cache_signature"] = cache_signature
            self._state["active_horizon"] = int(horizon)
            self._state["status"] = "completed"

    def set_error(self) -> None:
        with self._state_lock:
            self._state["status"] = "error"

    def restore_from_cache(self, cached_entry: dict, cache_signature: str, horizon: int, extend_logs: bool = False) -> None:
        with self._state_lock:
            self._state["eda"] = copy.deepcopy(cached_entry.get("eda"))
            self._state["automl"] = copy.deepcopy(cached_entry.get("automl"))
            if extend_logs:
                self._state["logs"].extend(copy.deepcopy(cached_entry.get("logs", [])))
            else:
                self._state["logs"] = copy.deepcopy(cached_entry.get("logs", []))
            self._state["cache_signature"] = cache_signature
            self._state["active_horizon"] = int(horizon)
            self._state["status"] = "completed"

    def reset_idle(self, logs: Optional[list[str]] = None, active_horizon: Optional[int] = None) -> None:
        with self._state_lock:
            self._state["status"] = "idle"
            self._state["eda"] = None
            self._state["automl"] = None
            self._state["logs"] = list(logs) if logs is not None else []
            self._state["cache_signature"] = None
            self._state["exogenous_degraded"] = False
            if active_horizon is not None:
                self._state["active_horizon"] = int(active_horizon)
            self._data_signature_base = None
            self._cache_invalidated = False
            self.retrain_pending = False
            self.pending_horizon = None


state_manager = PipelineStateManager()
_training_lock = threading.Lock()
_cache_lock = threading.RLock()


def load_results_cache() -> dict:
    """Carga el caché persistente de torneos desde disco de forma thread-safe."""
    with _cache_lock:
        if os.path.exists(CACHE_FILE_PATH):
            try:
                with open(CACHE_FILE_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except json.JSONDecodeError as e:
                print(f"Caché corrupto detectado, generando respaldo: {e}")
                backup_corrupt_file(CACHE_FILE_PATH)
                return {}
            except Exception as e:
                print(f"Error cargando caché de AutoML en disco: {e}")
        return {}


def save_results_cache(cache: dict):
    """Guarda el caché persistente de torneos en disco de forma atómica y thread-safe."""
    with _cache_lock:
        try:
            atomic_write_json(CACHE_FILE_PATH, cache, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error guardando caché de AutoML en disco: {e}")


def _hash_dataframe_content(hasher: "hashlib._Hash", label: str, df: Optional[pd.DataFrame]) -> None:
    """Agrega de forma determinista el contenido ordenado de un DataFrame a un hasher SHA-256."""
    hasher.update(f"{label}:".encode("utf-8"))
    if df is None or df.empty:
        hasher.update(b"<empty>|")
        return

    df_sorted = df.sort_index()
    cols = sorted(str(c) for c in df_sorted.columns)
    hasher.update((",".join(cols) + "|").encode("utf-8"))

    for idx, row in df_sorted.iterrows():
        idx_str = idx.isoformat() if hasattr(idx, "isoformat") else str(idx)
        parts = []
        for col in cols:
            val = row[col]
            try:
                fval = float(val)
                val_str = f"{round(fval, 8):.8f}" if math.isfinite(fval) else "nan"
            except (TypeError, ValueError):
                val_str = str(val)
            parts.append(val_str)
        hasher.update(f"{idx_str}={','.join(parts)};".encode("utf-8"))


def compute_tab_signature(df_tab: pd.DataFrame) -> str:
    """Calcula el SHA-256 determinista del contenido efectivo de df_tab."""
    hasher = hashlib.sha256()
    hasher.update(f"pipeline:{PIPELINE_VERSION}|".encode("utf-8"))
    _hash_dataframe_content(hasher, "tab", df_tab)
    return hasher.hexdigest()


def compute_data_signature_base(
    df_tab: pd.DataFrame,
    df_exo: Optional[pd.DataFrame] = None,
) -> str:
    """Calcula la firma SHA-256 determinista sobre (df_tab, df_exo, PIPELINE_VERSION)."""
    hasher = hashlib.sha256()
    hasher.update(f"pipeline:{PIPELINE_VERSION}|".encode("utf-8"))
    _hash_dataframe_content(hasher, "tab", df_tab)
    _hash_dataframe_content(hasher, "exo", df_exo)
    return hasher.hexdigest()


def get_data_signature_base() -> Optional[str]:
    """
    Obtiene la firma base desde memoria o metadatos en caché de disco sin realizar
    llamadas HTTP externas salientes.
    """
    cached_sig = state_manager.get_data_signature_base()
    if cached_sig is not None:
        return cached_sig
    if state_manager.is_cache_invalidated():
        return None

    cache = load_results_cache()
    active_h = str(state_manager.get_active_horizon())
    entry = cache.get(active_h)
    if isinstance(entry, dict) and entry.get("data_signature_base"):
        tab_sig = entry.get("tab_signature")
        if tab_sig:
            try:
                if compute_tab_signature(get_tab_data()) != tab_sig:
                    return None
            except Exception:
                return None
        sig = str(entry["data_signature_base"])
        state_manager.set_data_signature_base(sig)
        return sig
    return None


def add_log(message: str):
    """Registra un mensaje de log con timestamp y lo anexa de forma segura a la lista para el frontend."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    formatted_msg = f"[{timestamp}] {message}"
    print(formatted_msg)
    state_manager.add_log(formatted_msg)


def _run_single_pipeline(horizon: int) -> None:
    """Ejecuta una corrida individual del pipeline AutoML para el horizonte indicado."""
    try:
        set_global_seed(42)
        state_manager.set_running(horizon, reset_logs=True)

        add_log("Iniciando Pipeline de Ingesta y Procesamiento de Datos...")

        # 1. Ingesta
        add_log("Cargando serie histórica de Tasa TAB desde CSV...")
        df_tab = get_tab_data()
        df_tab_window = df_tab if horizon >= 90 else df_tab.tail(1000)

        if len(df_tab_window) > 0 and hasattr(df_tab_window.index.min(), "year"):
            start_year = max(2010, int(df_tab_window.index.min().year) - 1)
        else:
            start_year = 2023

        add_log(
            f"Consultando variables exógenas (TPM e IPC) desde {start_year} a través de micro-scrapers..."
        )
        df_exo = get_exogenous_data(start_year=start_year)

        # Actualizar firma base e individual determinista (SHA-256 del contenido)
        sig_base = compute_data_signature_base(df_tab, df_exo)
        tab_sig = compute_tab_signature(df_tab)
        state_manager.set_data_signature_base(sig_base)
        sig = f"{sig_base}_{horizon}"

        # Comprobar si ya existe en el caché persistente en disco para este horizonte
        cache = load_results_cache()
        horizon_str = str(horizon)
        if horizon_str in cache and cache[horizon_str].get("cache_signature") == sig:
            add_log(" [Caché] Datos históricos y horizonte sin variaciones detectadas en disco.")
            add_log(" [Caché] Cargando de forma instantánea resultados optimizados de AutoML y EDA...")
            cached_entry = cache[horizon_str]
            state_manager.restore_from_cache(cached_entry, sig, horizon, extend_logs=True)
            return

        # 2. EDA
        add_log("Ejecutando Análisis Exploratorio de Datos (EDA) y pruebas de estacionariedad...")
        eda_report = run_eda(df_tab_window, df_exo)
        state_manager.set_eda(eda_report)

        # 3. Features
        add_log("Aplicando Ingeniería de Características (rezagos de 1, 7 y 30 días, medias móviles)...")
        df_feats = build_features(df_tab_window, df_exo)

        # 4. Torneo AutoML
        add_log(f"Lanzando torneo de competencia AutoML concurrente (Horizonte de proyección: {horizon} días)...")
        torneo = run_automl_tournament(df_feats, horizon=horizon, log_callback=add_log)

        # Guardar firma y completar estado
        state_manager.set_completed(eda_report, torneo, sig, horizon)
        add_log("Pipeline AutoML v3.0 finalizado con éxito absoluto. Resultados listos.")

        snap = state_manager.get_status_snapshot()
        cache[horizon_str] = {
            "cache_signature": sig,
            "data_signature_base": sig_base,
            "tab_signature": tab_sig,
            "eda": snap["eda"],
            "automl": snap["automl"],
            "logs": snap["logs"],
        }
        save_results_cache(cache)

    except Exception as e:
        state_manager.set_error()
        add_log(f"🚨 ERROR CRÍTICO en el pipeline: {str(e)}")


def execute_pipeline(horizon: int):
    """Ejecuta el pipeline con exclusión mutua (_training_lock) y procesa cualquier reentrenamiento pendiente."""
    with _training_lock:
        current_horizon = horizon
        while True:
            _run_single_pipeline(current_horizon)
            next_horizon = state_manager.consume_pending_retrain()
            if next_horizon is None:
                break
            current_horizon = next_horizon


def trigger_retrain(
    horizon: Optional[int] = None,
    background_tasks: Optional[BackgroundTasks] = None,
) -> bool:
    """
    Coordina solicitudes de reentrenamiento desde ingesta o watcher sin superar
    1 ejecución concurrente. Si ya hay un entrenamiento corriendo, guarda pending_horizon.
    Retorna True si se lanzó una nueva ejecución, False si quedó encolada como pendiente.
    """
    target_horizon = horizon if horizon is not None else state_manager.get_active_horizon()
    should_launch = state_manager.schedule_or_mark_retrain(target_horizon)
    if not should_launch:
        add_log(
            f"⏳ [Reentrenamiento] Torneo en curso. Se encola reentrenamiento pendiente para horizonte {target_horizon} días."
        )
        return False

    if background_tasks is not None:
        background_tasks.add_task(execute_pipeline, target_horizon)
    else:
        execute_pipeline(target_horizon)
    return True


def _run_watcher_iteration(last_web_sync_time: float) -> float:
    """Ejecuta un ciclo de vigilancia local y web respetando el active_horizon actual."""
    # 1. Monitoreo Local de Descargas
    try:
        file_path, net_added = check_and_import_local_downloads()
        if file_path:
            if net_added > 0:
                add_log(f"🔔 [Auto-Detector] Excel oficial de la CBF detectado en Descargas: '{os.path.basename(file_path)}'")
                add_log(f"✅ [Auto-Detector] Se acoplaron e integraron con éxito {net_added} registros nuevos/actualizados.")
                state_manager.invalidate_cache()
                trigger_retrain(state_manager.get_active_horizon())
            elif net_added == -1:
                add_log(f"⚠️ [Auto-Detector] Archivo de la CBF '{os.path.basename(file_path)}' detectado en Descargas pero falló la importación.")
    except Exception as e:
        logger.warning("Error en hilo de Auto-Detector Local: %s", e)

    # 2. Monitoreo Web de la CBF (cada 1 hora = 3600 segundos)
    current_time = time.time()
    if current_time - last_web_sync_time >= 3600:
        logger.info("Iniciando sincronización web automática de la CBF...")
        try:
            web_added = sync_cbf_historical_data_from_web()
            last_web_sync_time = current_time
            if web_added > 0:
                add_log("🔔 [Auto-Detector Web] Nueva data detectada y sincronizada directamente desde la CBF!")
                add_log(f"✅ [Auto-Detector Web] Se acoplaron {web_added} registros nuevos directamente desde la web.")
                state_manager.invalidate_cache()
                trigger_retrain(state_manager.get_active_horizon())
            else:
                logger.info("Sincronización automática finalizada sin cambios detectados.")
        except Exception as e:
            logger.warning("Error en sincronización web automática en segundo plano: %s", e)
            last_web_sync_time = current_time - 3300  # Vuelve a intentar en 300s (5m)

    return last_web_sync_time


def start_background_watcher(
    stop_event: Optional[threading.Event] = None,
    poll_interval: float = 10.0,
    initial_delay: float = 5.0,
) -> threading.Thread:
    """Lanza un hilo demonio cancelable que monitorea Descargas e ingesta web de la CBF."""
    event = stop_event if stop_event is not None else threading.Event()

    def watcher_thread():
        if event.wait(initial_delay):
            return
        logger.info("Hilo de monitoreo de Descargas e Ingesta Web iniciado.")
        last_web_sync_time = 0.0

        while not event.is_set():
            last_web_sync_time = _run_watcher_iteration(last_web_sync_time)
            if event.wait(poll_interval):
                break

    t = threading.Thread(target=watcher_thread, daemon=True, name="cbf-watcher")
    t.start()
    return t


@app.get("/", response_model=RootResponse)
def read_root():
    return {"message": "AutoML Engine is running"}


@app.post(
    "/api/data/append-manual",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_key)],
)
def append_manual(
    record: ManualRecord,
    background_tasks: BackgroundTasks,
    horizon: int = Query(default=30, ge=7, le=365),
):
    """
    Ingresa una fila manual (Fecha y Tasa_TAB) directamente desde el Frontend,
    deduplica y ejecuta asincronamente el reentrenamiento de la suite de AutoML.
    """
    try:
        fecha_parsed = datetime.strptime(record.fecha, "%d-%m-%Y")
        df = pd.DataFrame([{
            'Fecha': fecha_parsed,
            'Tasa_TAB': record.tasa_tab
        }])

        net_added = append_and_deduplicate(df)

        # Invalidar la firma del caché para asegurar que no se salte el entrenamiento
        state_manager.invalidate_cache()

        # Disparar pipeline en segundo plano respetando exclusión mutua
        trigger_retrain(horizon, background_tasks=background_tasks)

        return {
            "status": "success",
            "message": f"Registro ingresado con exito. Neto agregado/actualizado: {net_added} fila.",
            "auto_train_triggered": True,
            "net_added": net_added,
            "discarded_rows": 0,
            "horizon": horizon,
        }
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        logger.warning("Archivo histórico no encontrado en append_manual: %s", exc)
        raise HTTPException(
            status_code=404,
            detail="No se encontró el archivo histórico base de datos.",
        )
    except ValueError as exc:
        logger.warning("Datos inválidos en append_manual: %s", exc)
        raise HTTPException(
            status_code=422,
            detail="Los datos ingresados no cumplen con el esquema requerido.",
        )
    except Exception as exc:
        return _safe_server_error_response("append_manual", exc)


def _parse_uploaded_csv(file_path: str) -> pd.DataFrame:
    """Lee un archivo CSV subido validando codificación controlada y exactamente 2 columnas."""
    df = None
    last_decode_error = None
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(file_path, sep=";", decimal=",", encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_decode_error = exc
    if df is None:
        raise HTTPException(
            status_code=422,
            detail="No se pudo decodificar el archivo CSV en UTF-8 ni Latin-1.",
        ) from last_decode_error

    if df.shape[1] != 2:
        raise HTTPException(
            status_code=422,
            detail=f"El archivo CSV debe tener exactamente 2 columnas (Fecha;Tasa_TAB). Detectadas: {df.shape[1]}.",
        )

    df.columns = ["Fecha", "Tasa_TAB"]
    return df


@app.post(
    "/api/data/upload-file",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_key)],
)
def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    horizon: int = Query(default=30, ge=7, le=365),
):
    """
    Permite cargar un archivo de actualización (CSV o Excel) mediante arrastrar y soltar
    o selección en la interfaz, valida seguridad/esquemas, deduplica contra el histórico y reentrena.
    """
    if not file.filename or not file.filename.strip():
        raise HTTPException(status_code=400, detail="El nombre del archivo no puede estar vacío.")

    safe_filename = Path(file.filename.replace("\\", "/")).name.strip()
    if not safe_filename or safe_filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido.")

    ext = Path(safe_filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Extensión no permitida. Solo se aceptan archivos .csv, .xlsx o .xls.",
        )

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
            temp_path = tmp_file.name
            total_bytes = 0
            while True:
                chunk = file.file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="El archivo excede el límite máximo permitido de 10 MB.",
                    )
                tmp_file.write(chunk)
            tmp_file.flush()

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="El archivo subido está vacío.")

        # Validar firma binaria para archivos Excel antes de invocar parsers
        with open(temp_path, "rb") as f_sig:
            magic = f_sig.read(4)

        if ext == ".xlsx" and magic != b"PK\x03\x04":
            raise HTTPException(
                status_code=415,
                detail="El archivo .xlsx no posee una firma binaria ZIP válida.",
            )
        if ext == ".xls" and magic != b"\xD0\xCF\x11\xE0":
            raise HTTPException(
                status_code=415,
                detail="El archivo .xls no posee una firma binaria OLE válida.",
            )

        if ext in {".xlsx", ".xls"}:
            df = parse_cbf_excel(temp_path)
        else:
            df = _parse_uploaded_csv(temp_path)

        valid_df, discarded_rows = validate_tab_dataframe(df)
        if valid_df.empty:
            raise HTTPException(
                status_code=422,
                detail="El archivo no contiene registros válidos según el esquema TabRowSchema.",
            )

        net_added = append_and_deduplicate(valid_df)

        # Invalida firma del cache
        state_manager.invalidate_cache()

        # Reentrenamiento coordinado
        trigger_retrain(horizon, background_tasks=background_tasks)

        return {
            "status": "success",
            "message": f"Archivo '{safe_filename}' acoplado con exito. Neto agregado/actualizado: {net_added} filas.",
            "auto_train_triggered": True,
            "net_added": net_added,
            "discarded_rows": discarded_rows,
            "horizon": horizon,
        }
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        logger.warning("Archivo histórico no encontrado en upload_file: %s", exc)
        raise HTTPException(
            status_code=404,
            detail="No se encontró el archivo histórico base de datos.",
        )
    except ValueError as exc:
        logger.warning("Archivo inválido en upload_file: %s", exc)
        raise HTTPException(
            status_code=422,
            detail="El archivo cargado contiene datos o estructura inválida.",
        )
    except Exception as exc:
        return _safe_server_error_response("upload_file", exc)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


@app.post(
    "/api/data/import-cbf-excel",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_key)],
)
def import_cbf_excel_local(
    background_tasks: BackgroundTasks,
    horizon: int = Query(default=30, ge=7, le=365),
):
    """
    Fuerza el escaneo instantáneo de la carpeta de Descargas configurada y
    acopla cualquier archivo nuevo encontrado.
    """
    try:
        file_path, net_added = check_and_import_local_downloads()
        if file_path:
            if net_added > 0:
                state_manager.invalidate_cache()
                trigger_retrain(horizon, background_tasks=background_tasks)
                return {
                    "status": "success",
                    "message": f"Excel de la CBF '{os.path.basename(file_path)}' importado con éxito. Neto agregado/actualizado: {net_added} filas.",
                    "auto_train_triggered": True,
                    "net_added": net_added,
                    "discarded_rows": 0,
                    "horizon": horizon,
                }
            elif net_added == 0:
                return {
                    "status": "success",
                    "message": f"El archivo '{os.path.basename(file_path)}' ya había sido procesado previamente. No se requieren cambios.",
                    "auto_train_triggered": False,
                    "net_added": 0,
                    "discarded_rows": 0,
                    "horizon": horizon,
                }
            else:
                raise HTTPException(status_code=400, detail="Ocurrió un error al procesar el archivo Excel detectado.")
        else:
            raise HTTPException(
                status_code=404,
                detail="No se encontraron archivos Excel oficiales de la CBF ('Tasas-TAB-TADO-Historicas-*.xlsx') en la carpeta de Descargas configurada."
            )
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        logger.warning("Recurso no encontrado en import_cbf_excel_local: %s", exc)
        raise HTTPException(
            status_code=404,
            detail="No se encontró el archivo o directorio solicitado.",
        )
    except ValueError as exc:
        logger.warning("Error de validación en import_cbf_excel_local: %s", exc)
        raise HTTPException(
            status_code=422,
            detail="El archivo Excel detectado contiene datos inválidos.",
        )
    except Exception as exc:
        return _safe_server_error_response("import_cbf_excel_local", exc)


@app.post(
    "/api/data/sync-cbf-web",
    response_model=SyncWebResponse,
    dependencies=[Depends(verify_api_key)],
)
def sync_cbf_web(
    background_tasks: BackgroundTasks,
    horizon: int = Query(default=30, ge=7, le=365),
):
    """
    Se conecta directamente al portal de la CBF, descarga de forma automática
    e invisible el Excel histórico, acopla los datos y dispara el reentrenamiento
    si se detectan nuevos registros en el portal.
    """
    try:
        add_log("Iniciando sincronización web interactiva con el portal oficial de la CBF...")
        net_added = sync_cbf_historical_data_from_web()

        if net_added > 0:
            add_log(f"✅ Sincronización web exitosa. Se incorporaron {net_added} registros nuevos.")
            state_manager.invalidate_cache()
            # Disparar reentrenamiento en segundo plano
            trigger_retrain(horizon, background_tasks=background_tasks)
            return {
                "status": "success",
                "message": f"Sincronización directa exitosa. Se acoplaron {net_added} registros nuevos del portal CBF. Reentrenamiento iniciado.",
                "net_added": net_added,
                "discarded_rows": 0,
                "auto_train_triggered": True,
                "horizon": horizon,
            }
        else:
            add_log("Sincronización web completada. La serie histórica ya está al día con el portal de la CBF.")
            return {
                "status": "success",
                "message": "La base de datos de tasas históricas ya se encuentra 100% al día con el portal oficial de la CBF.",
                "net_added": 0,
                "discarded_rows": 0,
                "auto_train_triggered": False,
                "horizon": horizon,
            }
    except HTTPException:
        raise
    except ValueError as exc:
        error_id = uuid.uuid4().hex[:12]
        logger.warning("Validación fallida en sync_cbf_web [%s]: %s", error_id, exc)
        add_log(f"❌ Falló la validación durante la sincronización directa (ref: {error_id}).")
        raise HTTPException(
            status_code=502,
            detail=f"La respuesta del portal CBF no superó la validación de seguridad o formato (error_id: {error_id}).",
        )
    except Exception as exc:
        add_log("❌ Falló la sincronización directa con el portal de la CBF.")
        return _safe_server_error_response("sync_cbf_web", exc)


@app.post(
    "/api/automl/start",
    response_model=StartResponse,
    dependencies=[Depends(verify_api_key)],
)
def start_automl(
    background_tasks: BackgroundTasks,
    horizon: int = Query(default=30, ge=7, le=365),
):
    """Inicia el proceso de reentrenamiento autonomo en background con el horizonte dinamico solicitado."""
    if not state_manager.try_start_run(horizon):
        return {
            "message": "El entrenamiento ya esta en curso.",
            "started": False,
            "horizon": state_manager.get_active_horizon(),
        }

    background_tasks.add_task(execute_pipeline, horizon)
    return {
        "message": f"Competencia AutoML (horizonte: {horizon} dias) iniciada en segundo plano.",
        "started": True,
        "horizon": horizon,
    }


@app.get("/api/automl/status", response_model=StatusResponse)
def get_status(horizon: Optional[int] = Query(default=None, ge=7, le=365)):
    """Consulta el estado, logs e historial para un horizonte específico usando el caché inteligente sin I/O externo."""
    snap = state_manager.get_status_snapshot()
    if snap["status"] == "running":
        return snap

    if horizon is not None:
        state_manager.set_active_horizon(horizon)
        sig_base = get_data_signature_base()
        sig = f"{sig_base}_{horizon}" if sig_base else None

        # Primero ver si el estado en memoria ya tiene el horizonte y firma correctos
        if sig and snap["cache_signature"] == sig and snap["automl"] is not None:
            snap["active_horizon"] = horizon
            return snap

        # Si no, ver en el caché persistente en disco
        if sig:
            cache = load_results_cache()
            horizon_str = str(horizon)
            if horizon_str in cache:
                cached_entry = cache[horizon_str]
                if cached_entry.get("cache_signature") == sig:
                    state_manager.restore_from_cache(cached_entry, sig, horizon, extend_logs=False)
                    return state_manager.get_status_snapshot()

        # Si no coincide o no hay caché, resetear a idle para este horizonte
        state_manager.reset_idle(
            logs=[f"Sin proyección entrenada en caché para {horizon} días con los datos actuales."],
            active_horizon=horizon,
        )
        return state_manager.get_status_snapshot()

    return snap


@app.get("/api/automl/history", response_model=list[HistoryEntry])
def get_history():
    """Consulta el historial de torneos pasados."""
    return get_tournament_history()

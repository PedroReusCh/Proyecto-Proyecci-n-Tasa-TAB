from contextlib import asynccontextmanager
from datetime import datetime
import hmac
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Literal, Optional
import uuid

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel

from backend.automl.orchestrator import get_tournament_history, run_automl_tournament
from backend.config import Settings, configure_logging, get_settings
from backend.data.external_api import get_exogenous_data
from backend.data.ingestion import get_tab_data, resolve_csv_path
from backend.data.ingestion_manager import (
    append_and_deduplicate,
    check_and_import_local_downloads,
    parse_cbf_excel,
    sync_cbf_historical_data_from_web,
    validate_tab_dataframe,
)
from backend.services.cache_service import (
    MAX_UI_LOGS,
    PIPELINE_VERSION,
    CacheService,
    PipelineStateManager,
    compute_data_signature_base as _compute_data_signature_base,
    compute_tab_signature as _compute_tab_signature,
)
from backend.services.pipeline_service import PipelineService, _accepts_kwarg
from backend.services.watcher_service import WatcherService
from backend.utils.reproducibility import set_global_seed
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

configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()

_DEFAULT_CACHE_FILE_PATH = str(settings.cache_file_path)
CACHE_FILE_PATH = _DEFAULT_CACHE_FILE_PATH


class HealthResponse(BaseModel):
    """Esquema de respuesta del endpoint de salud del servicio."""

    status: Literal["healthy", "degraded", "unhealthy"]
    csv_readable: bool
    watcher_alive: bool
    disk_writable: bool
    detail: Optional[str] = None


def _resolve_cache_file_path() -> str:
    if CACHE_FILE_PATH != _DEFAULT_CACHE_FILE_PATH:
        return CACHE_FILE_PATH
    return str(get_settings().cache_file_path)


def get_cors_origins() -> list[str]:
    """Lee TAB_CORS_ORIGINS (coma-separado) desde Settings con fallback seguro a localhost."""
    return get_settings().cors_origins_list


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Dependencia opcional de autenticación por X-API-Key (desactivada si TAB_API_KEY está vacía)."""
    expected_key = (get_settings().api_key or "").strip()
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


def _call_tournament(df: pd.DataFrame, **kwargs) -> dict:
    """Invoca run_automl_tournament propagando únicamente los kwargs aceptados por la función/mock."""
    fn = run_automl_tournament
    filtered: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in ("horizon", "log_callback") or _accepts_kwarg(fn, k):
            filtered[k] = v
    return fn(df, **filtered)


# Instancias por defecto enlazadas a app.state y fachadas compatibles
state_manager = PipelineStateManager(max_ui_logs=MAX_UI_LOGS)
_DEFAULT_CACHE_SERVICE = CacheService(
    state_manager=state_manager,
    cache_path_resolver=_resolve_cache_file_path,
    tab_loader=lambda: get_tab_data(),
    pipeline_version_resolver=lambda: PIPELINE_VERSION,
)
_DEFAULT_PIPELINE_SERVICE = PipelineService(
    cache_service=_DEFAULT_CACHE_SERVICE,
    settings_provider=get_settings,
    tab_loader=lambda: get_tab_data(),
    exo_loader=lambda start_year=2023: get_exogenous_data(start_year=start_year),
    eda_runner=lambda df, exo: run_eda(df, exo),
    feature_builder=lambda df, exo: build_features(df, exo),
    tournament_runner=_call_tournament,
    history_loader=lambda: get_tournament_history(),
    seed_setter=set_global_seed,
)
_DEFAULT_WATCHER_SERVICE = WatcherService(
    pipeline_service=_DEFAULT_PIPELINE_SERVICE,
    cache_service=_DEFAULT_CACHE_SERVICE,
    settings_provider=get_settings,
    local_importer=lambda: check_and_import_local_downloads(),
    web_syncer=lambda: sync_cbf_historical_data_from_web(),
    retrain_trigger=lambda horizon=None, background_tasks=None: trigger_retrain(
        horizon, background_tasks=background_tasks
    ),
)

cache_service = _DEFAULT_CACHE_SERVICE
pipeline_service = _DEFAULT_PIPELINE_SERVICE
watcher_service = _DEFAULT_WATCHER_SERVICE


# Fachadas compatibles con importaciones y monkeypatching de pruebas previas
def run_eda(df_tab: pd.DataFrame, df_exo: Optional[pd.DataFrame] = None) -> dict:
    from backend.eda.exploratory import run_eda as _run_eda

    return _run_eda(df_tab, df_exo)


def build_features(
    df_tab: pd.DataFrame,
    df_exo: Optional[pd.DataFrame] = None,
    lag_list: list[int] | None = None,
) -> pd.DataFrame:
    from backend.features.engineering import build_features as _build_features

    if lag_list is None:
        return _build_features(df_tab, df_exo)
    return _build_features(df_tab, df_exo, lag_list=lag_list)


def load_results_cache() -> dict:
    return _DEFAULT_CACHE_SERVICE.load_results_cache()


def save_results_cache(cache: dict) -> None:
    _DEFAULT_CACHE_SERVICE.save_results_cache(cache)


def compute_tab_signature(df_tab: pd.DataFrame) -> str:
    return _compute_tab_signature(df_tab, pipeline_version=PIPELINE_VERSION)


def compute_data_signature_base(
    df_tab: pd.DataFrame,
    df_exo: Optional[pd.DataFrame] = None,
) -> str:
    return _compute_data_signature_base(df_tab, df_exo, pipeline_version=PIPELINE_VERSION)


def get_data_signature_base() -> Optional[str]:
    return _DEFAULT_CACHE_SERVICE.get_data_signature_base()


def add_log(message: str) -> None:
    _DEFAULT_PIPELINE_SERVICE.add_log(message)


def execute_pipeline(horizon: int) -> None:
    _DEFAULT_PIPELINE_SERVICE.execute_pipeline(horizon)


def trigger_retrain(
    horizon: Optional[int] = None,
    background_tasks: Optional[BackgroundTasks] = None,
) -> bool:
    if execute_pipeline is not _default_execute_pipeline:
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
    return _DEFAULT_PIPELINE_SERVICE.trigger_retrain(horizon=horizon, background_tasks=background_tasks)


def _run_watcher_iteration(last_web_sync_time: float) -> float:
    return _DEFAULT_WATCHER_SERVICE.run_iteration(last_web_sync_time)


def start_background_watcher(
    stop_event: Optional[threading.Event] = None,
    poll_interval: float = 10.0,
    initial_delay: float = 5.0,
) -> threading.Thread:
    return _DEFAULT_WATCHER_SERVICE.start(
        stop_event=stop_event,
        poll_interval=poll_interval,
        initial_delay=initial_delay,
    )


_default_execute_pipeline = execute_pipeline
_default_trigger_retrain = trigger_retrain
_default_get_data_signature_base = get_data_signature_base
_default_load_results_cache = load_results_cache
_default_get_tournament_history = get_tournament_history


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestiona el ciclo de vida de la aplicación y el apagado ordenado del watcher."""
    cfg = get_settings()
    app.state.settings = cfg
    app.state.cache_service = cache_service
    app.state.pipeline_service = pipeline_service
    app.state.watcher_service = watcher_service

    stop_event = threading.Event()
    watcher_thread = None
    app.state.watcher_stop_event = stop_event
    app.state.watcher_thread = None
    if cfg.enable_background_watcher:
        watcher_thread = app.state.watcher_service.start(stop_event=stop_event)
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

app.state.settings = settings
app.state.cache_service = cache_service
app.state.pipeline_service = pipeline_service
app.state.watcher_service = watcher_service

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)


def get_app_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def get_cache_service(request: Request) -> CacheService:
    return getattr(request.app.state, "cache_service", _DEFAULT_CACHE_SERVICE)


def get_pipeline_service(request: Request) -> PipelineService:
    return getattr(request.app.state, "pipeline_service", _DEFAULT_PIPELINE_SERVICE)


def get_watcher_service(request: Request) -> WatcherService:
    return getattr(request.app.state, "watcher_service", _DEFAULT_WATCHER_SERVICE)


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


@app.get("/", response_model=RootResponse)
def read_root():
    return {"message": "AutoML Engine is running"}


@app.get("/health", response_model=HealthResponse)
def health_check(
    watcher_svc: WatcherService = Depends(get_watcher_service),
):
    """Verifica legibilidad de CSV_PATH, estado del watcher y capacidad de escritura en disco."""
    target_csv = resolve_csv_path()
    csv_readable = False
    if os.path.isfile(target_csv):
        try:
            with open(target_csv, "r", encoding="utf-8") as f:
                csv_readable = bool(f.readline())
        except (OSError, UnicodeDecodeError):
            csv_readable = False

    cache_dir = Path(_resolve_cache_file_path()).resolve().parent
    disk_writable = False
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(cache_dir), prefix=".health_", delete=True) as tmp:
            tmp.write(b"ok")
            tmp.flush()
        disk_writable = True
    except OSError:
        disk_writable = False

    watcher_alive = watcher_svc.is_alive()
    if not csv_readable or not disk_writable:
        payload = HealthResponse(
            status="unhealthy",
            csv_readable=csv_readable,
            watcher_alive=watcher_alive,
            disk_writable=disk_writable,
            detail="El CSV histórico no existe/no es legible o el almacenamiento no permite escritura.",
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    return HealthResponse(
        status="healthy",
        csv_readable=True,
        watcher_alive=watcher_alive,
        disk_writable=True,
        detail="Servicio operativo.",
    )


@app.post(
    "/api/data/append-manual",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_key)],
)
def append_manual(
    record: ManualRecord,
    background_tasks: BackgroundTasks,
    horizon: int = Query(default=30, ge=7, le=365),
    cache_svc: CacheService = Depends(get_cache_service),
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
):
    """
    Ingresa una fila manual (Fecha y Tasa_TAB) directamente desde el Frontend,
    deduplica y ejecuta asincronamente el reentrenamiento de la suite de AutoML.
    """
    try:
        fecha_parsed = datetime.strptime(record.fecha, "%d-%m-%Y")
        df = pd.DataFrame([{
            "Fecha": fecha_parsed,
            "Tasa_TAB": record.tasa_tab,
        }])

        net_added = append_and_deduplicate(df)
        cache_svc.state_manager.invalidate_cache()

        if pipeline_svc is _DEFAULT_PIPELINE_SERVICE:
            trigger_retrain(horizon, background_tasks=background_tasks)
        else:
            pipeline_svc.trigger_retrain(horizon, background_tasks=background_tasks)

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
    cache_svc: CacheService = Depends(get_cache_service),
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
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
        cache_svc.state_manager.invalidate_cache()

        if pipeline_svc is _DEFAULT_PIPELINE_SERVICE:
            trigger_retrain(horizon, background_tasks=background_tasks)
        else:
            pipeline_svc.trigger_retrain(horizon, background_tasks=background_tasks)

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
    cache_svc: CacheService = Depends(get_cache_service),
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
):
    """
    Fuerza el escaneo instantáneo de la carpeta de Descargas configurada y
    acopla cualquier archivo nuevo encontrado.
    """
    try:
        file_path, net_added = check_and_import_local_downloads()
        if file_path:
            if net_added > 0:
                cache_svc.state_manager.invalidate_cache()
                if pipeline_svc is _DEFAULT_PIPELINE_SERVICE:
                    trigger_retrain(horizon, background_tasks=background_tasks)
                else:
                    pipeline_svc.trigger_retrain(horizon, background_tasks=background_tasks)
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
                detail="No se encontraron archivos Excel oficiales de la CBF ('Tasas-TAB-TADO-Historicas-*.xlsx') en la carpeta de Descargas configurada.",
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
    cache_svc: CacheService = Depends(get_cache_service),
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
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
            cache_svc.state_manager.invalidate_cache()
            if pipeline_svc is _DEFAULT_PIPELINE_SERVICE:
                trigger_retrain(horizon, background_tasks=background_tasks)
            else:
                pipeline_svc.trigger_retrain(horizon, background_tasks=background_tasks)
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
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
):
    """Inicia el proceso de reentrenamiento autonomo en background con el horizonte dinamico solicitado."""
    if pipeline_svc is _DEFAULT_PIPELINE_SERVICE and execute_pipeline is not _default_execute_pipeline:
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
    return pipeline_svc.try_start(horizon, background_tasks=background_tasks)


@app.get("/api/automl/status", response_model=StatusResponse)
def get_status(
    horizon: Optional[int] = Query(default=None, ge=7, le=365),
    cache_svc: CacheService = Depends(get_cache_service),
):
    """Consulta el estado, logs e historial para un horizonte específico usando el caché inteligente sin I/O externo."""
    if cache_svc is _DEFAULT_CACHE_SERVICE and (
        get_data_signature_base is not _default_get_data_signature_base
        or load_results_cache is not _default_load_results_cache
    ):
        snap = state_manager.get_status_snapshot()
        if snap["status"] == "running":
            return snap
        if horizon is not None:
            state_manager.set_active_horizon(horizon)
            sig_base = get_data_signature_base()
            sig = f"{sig_base}_{horizon}" if sig_base else None
            if sig and snap["cache_signature"] == sig and snap["automl"] is not None:
                snap["active_horizon"] = horizon
                return snap
            if sig:
                cache = load_results_cache()
                horizon_str = str(horizon)
                if horizon_str in cache and cache[horizon_str].get("cache_signature") == sig:
                    state_manager.restore_from_cache(
                        cache[horizon_str], sig, horizon, extend_logs=False
                    )
                    return state_manager.get_status_snapshot()
            state_manager.reset_idle(
                logs=[f"Sin proyección entrenada en caché para {horizon} días con los datos actuales."],
                active_horizon=horizon,
            )
            return state_manager.get_status_snapshot()
        return snap

    return cache_svc.resolve_status_for_horizon(horizon)


@app.get("/api/automl/history", response_model=list[HistoryEntry])
def get_history(
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
):
    """Consulta el historial de torneos pasados."""
    if pipeline_svc is _DEFAULT_PIPELINE_SERVICE and get_tournament_history is not _default_get_tournament_history:
        return get_tournament_history()
    return pipeline_svc.get_history()

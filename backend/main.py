from fastapi import FastAPI, BackgroundTasks, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from pathlib import Path
from typing import Optional
import copy
import tempfile
import shutil
import pandas as pd
import threading
import time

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

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
UPLOAD_CHUNK_SIZE = 64 * 1024        # 64 KB
ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls"}

app = FastAPI(
    title="Tasa TAB AutoML Engine",
    description="Motor de Machine Learning para estimación temporal de Tasa Activa Bancaria.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import json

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
            "active_horizon": 30,
        }
        self._data_signature_base: Optional[str] = None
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

    def invalidate_cache(self) -> None:
        with self._state_lock:
            self._state["cache_signature"] = None
            self._data_signature_base = None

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
            if active_horizon is not None:
                self._state["active_horizon"] = int(active_horizon)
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


def get_data_signature_base() -> str:
    """Obtiene o calcula la firma base de los datos (TAB + exógenas) sin repetir llamadas a red innecesarias."""
    cached_sig = state_manager.get_data_signature_base()
    if cached_sig is None:
        try:
            df_tab = get_tab_data()
            df_exo = get_exogenous_data(start_year=2023)
            cached_sig = f"{df_tab.index.max()}_{len(df_tab)}_{df_exo.index.max()}_{len(df_exo)}"
            state_manager.set_data_signature_base(cached_sig)
        except Exception as e:
            print(f"Error al calcular firma base de datos (usando firma temporal): {e}")
            cached_sig = "error_fallback_sig"
            state_manager.set_data_signature_base(cached_sig)
    return cached_sig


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

        # Actualizar firma base e individual
        sig_base = f"{df_tab.index.max()}_{len(df_tab)}_{df_exo.index.max()}_{len(df_exo)}"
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


def start_background_watcher():
    """Lanza un hilo demonio que monitorea periódicamente la carpeta de Descargas e ingesta web de la CBF."""
    def watcher_thread():
        # Esperar 5 segundos a que la API levante por completo
        time.sleep(5)
        print(" [Auto-Detector] Hilo de monitoreo de Descargas e Ingesta Web iniciado.")

        last_web_sync_time = 0  # 0 para forzar la primera sincronización al inicio

        while True:
            # 1. Monitoreo Local de Descargas (cada 10 segundos)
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
                print(f"Error en hilo de Auto-Detector Local: {e}")

            # 2. Monitoreo Web de la CBF (cada 1 hora = 3600 segundos)
            current_time = time.time()
            if current_time - last_web_sync_time >= 3600:
                print(" [Auto-Detector Web] Iniciando sincronización web automática de la CBF...")
                try:
                    web_added = sync_cbf_historical_data_from_web()
                    last_web_sync_time = current_time
                    if web_added > 0:
                        add_log("🔔 [Auto-Detector Web] Nueva data detectada y sincronizada directamente desde la CBF!")
                        add_log(f"✅ [Auto-Detector Web] Se acoplaron {web_added} registros nuevos directamente desde la web.")
                        state_manager.invalidate_cache()
                        trigger_retrain(state_manager.get_active_horizon())
                    else:
                        print(" [Auto-Detector Web] Sincronización automática finalizada sin cambios detectados.")
                except Exception as e:
                    print(f"Error en sincronización web automática en segundo plano: {e}")
                    # Reintentar un poco antes si falla (ej. en 5 minutos en vez de 1 hora)
                    last_web_sync_time = current_time - 3300  # Vuelve a intentar en 300s (5m)

            time.sleep(10)

    t = threading.Thread(target=watcher_thread, daemon=True)
    t.start()

@app.on_event("startup")
def startup_event():
    start_background_watcher()

class ManualRecord(BaseModel):
    fecha: str # Formato "DD-MM-YYYY"
    tasa_tab: float

@app.get("/")
def read_root():
    return {"message": "AutoML Engine is running"}

@app.post("/api/data/append-manual")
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
            "horizon": horizon,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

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


@app.post("/api/data/upload-file")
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
            "discarded_rows": discarded_rows,
            "horizon": horizon,
        }
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

@app.post("/api/data/import-cbf-excel")
def import_cbf_excel_local(
    background_tasks: BackgroundTasks,
    horizon: int = Query(default=30, ge=7, le=365),
):
    """
    Fuerza el escaneo instantáneo de la carpeta de Descargas del usuario y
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
                    "horizon": horizon,
                }
            elif net_added == 0:
                return {
                    "status": "success",
                    "message": f"El archivo '{os.path.basename(file_path)}' ya había sido procesado previamente. No se requieren cambios.",
                    "auto_train_triggered": False,
                    "horizon": horizon,
                }
            else:
                raise HTTPException(status_code=400, detail="Ocurrió un error al procesar el archivo Excel detectado.")
        else:
            raise HTTPException(
                status_code=404,
                detail="No se encontraron archivos Excel oficiales de la CBF ('Tasas-TAB-TADO-Historicas-*.xlsx') en tu carpeta de Descargas (C:\\Users\\preusc\\Downloads)"
            )
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/data/sync-cbf-web")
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
                "auto_train_triggered": True,
                "horizon": horizon,
            }
        else:
            add_log("Sincronización web completada. La serie histórica ya está al día con el portal de la CBF.")
            return {
                "status": "success",
                "message": "La base de datos de tasas históricas ya se encuentra 100% al día con el portal oficial de la CBF.",
                "net_added": 0,
                "auto_train_triggered": False,
                "horizon": horizon,
            }
    except Exception as e:
        add_log(f"❌ Falló la sincronización directa: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Ocurrió un error al conectarse o descargar del portal de la CBF: {str(e)}"
        )

@app.post("/api/automl/start")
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

@app.get("/api/automl/status")
def get_status(horizon: Optional[int] = Query(default=None, ge=7, le=365)):
    """Consulta el estado, logs e historial para un horizonte específico usando el caché inteligente."""
    snap = state_manager.get_status_snapshot()
    if snap["status"] == "running":
        return snap

    if horizon is not None:
        state_manager.set_active_horizon(horizon)
        sig_base = get_data_signature_base()
        sig = f"{sig_base}_{horizon}"

        # Primero ver si el estado en memoria ya tiene el horizonte y firma correctos
        if snap["cache_signature"] == sig and snap["automl"] is not None:
            snap["active_horizon"] = horizon
            return snap

        # Si no, ver en el caché persistente en disco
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

@app.get("/api/automl/history")
def get_history():
    """Consulta el historial de torneos pasados."""
    return get_tournament_history()

from datetime import date, datetime
import gc
import hashlib
import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Optional, Union
import uuid

import pandas as pd
from pydantic import ValidationError

from backend.automl.orchestrator import _determine_dl_seed_flags, run_automl_tournament
from backend.config import PROJECT_ROOT, get_settings, set_current_run_id
import backend.data.external_api as external_api_mod
from backend.data.ingestion import _csv_lock, get_tab_data, resolve_csv_path
from backend.data.ingestion_manager import (
    append_and_deduplicate,
    parse_cbf_excel,
    validate_tab_dataframe,
)
from backend.eda.exploratory import run_eda
from backend.features.engineering import build_features
from backend.services.cache_service import PIPELINE_VERSION, compute_tab_signature
from backend.utils.file_io import atomic_write_text
from backend.utils.reproducibility import set_global_seed
from backend.utils.schemas import ManualRecord

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB (alineado con BE-01 y FE-10)
ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# Exclusión mutua para evitar ejecuciones simultáneas en múltiples sesiones de Streamlit Cloud (1 GB RAM)
_streamlit_pipeline_lock = threading.Lock()

# Paleta canónica sincronizada 1:1 con frontend/src/constants/models.js
MODEL_COLORS: dict[str, str] = {
    "ARIMA": "#ec4899",
    "Prophet": "#10b981",
    "Holt-Winters": "#f59e0b",
    "Theta Method": "#d946ef",
    "XGBoost (Optuna)": "#c084fc",
    "LightGBM (Optuna)": "#22c55e",
    "CatBoost (Optuna)": "#38bdf8",
    "ElasticNet (Optuna)": "#a855f7",
    "N-BEATS (NeuralForecast)": "#06b6d4",
    "LSTM (Keras)": "#f43f5e",
    "LSTM (PyTorch)": "#6366f1",
    "Naive (Benchmark)": "#eab308",
}

MODEL_PORTFOLIO_PROFILES: dict[str, dict[str, Any]] = {
    "rapido_estadistico": {
        "label": "⚡ Rápido Estadístico (Instantáneo — ideal carga inicial Cloud)",
        "description": "Ejecuta ARIMA/SARIMAX, Holt-Winters, Theta Method y Naive (Benchmark) con bajo consumo de RAM.",
        "models": {"ARIMA", "Holt-Winters", "Theta Method", "Naive (Benchmark)"},
        "max_workers": 2,
    },
    "cloud_optimizado": {
        "label": "☁️ Torneo Cloud Optimizado (Estadísticos + Boosting Optuna — <1 GB RAM)",
        "description": "Incluye ARIMA, Holt-Winters, Theta, XGBoost, LightGBM, CatBoost, ElasticNet y Naive sin cargar redes profundas.",
        "models": {
            "ARIMA",
            "Holt-Winters",
            "Theta Method",
            "XGBoost (Optuna)",
            "LightGBM (Optuna)",
            "CatBoost (Optuna)",
            "ElasticNet (Optuna)",
            "Naive (Benchmark)",
        },
        "max_workers": 2,
    },
    "portafolio_completo": {
        "label": "🧠 Portafolio Completo v3.1 (11 modelos + Naive Benchmark)",
        "description": "Ejecuta el portafolio íntegro incluyendo Prophet, N-BEATS (NeuralForecast), LSTM (Keras) y LSTM (PyTorch).",
        "models": None,
        "max_workers": 2,
    },
}


def get_model_color(model_name: str) -> str:
    """Retorna el color hexadecimal canónico del modelo o un tono fallback determinista."""
    if model_name in MODEL_COLORS:
        return MODEL_COLORS[model_name]
    fallback = ["#14b8a6", "#f97316", "#84cc16", "#0ea5e9", "#e11d48", "#8b5cf6"]
    digest = hashlib.sha256(str(model_name).encode("utf-8")).digest()
    return fallback[digest[0] % len(fallback)]


def ensure_writable_data_dir(
    seed_csv_path: Optional[Union[str, Path]] = None,
    runtime_base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Garantiza que TAB_DATA_DIR, KERAS_HOME y MPLCONFIGDIR apunten a directorios escribibles aislados
    (p. ej. en Streamlit Cloud o bajo Controlled Folder Access), inicializando de forma atómica y
    thread-safe el CSV histórico semilla si aún no existe.
    """
    os.environ.setdefault("PYTHONHASHSEED", "42")

    seed_source = Path(seed_csv_path) if seed_csv_path is not None else (PROJECT_ROOT / "Tasa TAB UF 360 .csv")
    configured_env = (os.environ.get("TAB_DATA_DIR") or "").strip()

    if configured_env:
        target_dir = Path(configured_env)
    elif runtime_base_dir is not None:
        target_dir = Path(runtime_base_dir)
        os.environ["TAB_DATA_DIR"] = str(target_dir)
    else:
        target_dir = Path(tempfile.gettempdir()) / "tab_streamlit_data"
        os.environ["TAB_DATA_DIR"] = str(target_dir)

    target_dir.mkdir(parents=True, exist_ok=True)

    keras_dir = target_dir / ".keras"
    mpl_dir = target_dir / ".mplconfig"
    keras_dir.mkdir(parents=True, exist_ok=True)
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_HOME", str(keras_dir))
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    target_csv = target_dir / "Tasa TAB UF 360 .csv"
    with _csv_lock:
        if not target_csv.exists() and seed_source.is_file():
            seed_content = seed_source.read_text(encoding="utf-8")
            atomic_write_text(target_csv, seed_content, encoding="utf-8")

    return target_dir


def compute_csv_file_fingerprint(csv_path: Optional[Union[str, Path]] = None) -> str:
    """Calcula la huella SHA-256 actual del CSV activo para invalidar caché en Streamlit tras ingestas."""
    df_tab = get_tab_data(csv_path=csv_path)
    return compute_tab_signature(df_tab, pipeline_version=PIPELINE_VERSION)


def _normalize_date_to_dmy(fecha_input: Union[date, datetime, str]) -> str:
    if isinstance(fecha_input, datetime):
        return fecha_input.strftime("%d-%m-%Y")
    if isinstance(fecha_input, date):
        return fecha_input.strftime("%d-%m-%Y")
    if isinstance(fecha_input, str):
        raw = fecha_input.strip()
        for fmt in ("%d-%m-%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(raw, fmt).strftime("%d-%m-%Y")
            except ValueError:
                continue
        return raw
    raise ValueError("Formato de fecha inválido; utilice fecha válida DD-MM-YYYY o YYYY-MM-DD.")


def ingest_manual_tab_record(
    fecha_input: Union[date, datetime, str],
    tasa_input: float,
    csv_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Valida un registro manual mediante ManualRecord/TabRowSchema y lo persiste de forma atómica."""
    if isinstance(tasa_input, bool) or not isinstance(tasa_input, (int, float)):
        raise ValueError("La tasa TAB debe ser un número real finito entre 0 y 100 (no booleano).")

    fecha_str = _normalize_date_to_dmy(fecha_input)
    try:
        record = ManualRecord(fecha=fecha_str, tasa_tab=float(tasa_input))
    except ValidationError as exc:
        raise ValueError(f"Registro manual inválido según TabRowSchema: {exc}") from exc

    fecha_dt = datetime.strptime(record.fecha, "%d-%m-%Y")
    df_new = pd.DataFrame([{"Fecha": fecha_dt, "Tasa_TAB": record.tasa_tab}])
    net_added = append_and_deduplicate(df_new, csv_path=csv_path)
    return {
        "net_added": int(net_added),
        "fecha": record.fecha,
        "tasa_tab": float(record.tasa_tab),
    }


def _parse_csv_file_strict(file_path: str) -> pd.DataFrame:
    df = None
    last_err = None
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(file_path, sep=";", decimal=",", encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_err = exc
    if df is None:
        raise ValueError("No se pudo decodificar el archivo CSV en UTF-8 ni Latin-1.") from last_err
    if df.shape[1] != 2:
        raise ValueError(
            f"El archivo CSV debe contener exactamente 2 columnas (Fecha;Tasa_TAB). Detectadas: {df.shape[1]}."
        )
    df.columns = ["Fecha", "Tasa_TAB"]
    return df


def ingest_uploaded_tab_bytes(
    filename: str,
    raw_bytes: bytes,
    csv_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """
    Valida nombre seguro, extensión, tamaño máximo (10 MB), cabecera mágica binaria y esquema
    TabRowSchema antes de acoplar atómicamente los registros al CSV histórico.
    """
    if not filename or not str(filename).strip():
        raise ValueError("El nombre del archivo no puede estar vacío.")

    safe_name = Path(str(filename).replace("\\", "/")).name.strip()
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError("Nombre de archivo inválido.")

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError("Extensión no permitida. Solo se aceptan archivos .csv, .xlsx o .xls.")

    if raw_bytes is None or len(raw_bytes) == 0:
        raise ValueError("El archivo subido está vacío.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("El archivo excede el límite máximo permitido de 10 MB.")

    magic = raw_bytes[:4]
    if ext == ".xlsx" and magic != b"PK\x03\x04":
        raise ValueError("El archivo .xlsx no posee una firma binaria ZIP válida.")
    if ext == ".xls" and magic != b"\xD0\xCF\x11\xE0":
        raise ValueError("El archivo .xls no posee una firma binaria OLE válida.")

    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            temp_path = tmp.name
            tmp.write(raw_bytes)
            tmp.flush()

        if ext in {".xlsx", ".xls"}:
            parsed_df = parse_cbf_excel(temp_path)
        else:
            parsed_df = _parse_csv_file_strict(temp_path)

        valid_df, discarded_rows = validate_tab_dataframe(parsed_df)
        if valid_df.empty:
            raise ValueError("El archivo no contiene registros válidos según TabRowSchema.")

        net_added = append_and_deduplicate(valid_df, csv_path=csv_path)
        return {
            "filename": safe_name,
            "net_added": int(net_added),
            "discarded_rows": int(discarded_rows),
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def execute_streamlit_pipeline(
    horizon: int = 30,
    profile_key: str = "rapido_estadistico",
    timeout: int = 180,
    log_callback: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """
    Ejecuta el flujo analítico completo (Ingesta -> Exógenas Causales -> EDA -> Features Enfoque A
    -> Torneo Walk-Forward CV + Split Conformal 95%) con exclusión mutua y carga perezosa real
    optimizada para contenedores Cloud de 1 GB RAM.
    """
    if profile_key not in MODEL_PORTFOLIO_PROFILES:
        raise ValueError(f"Perfil de modelos desconocido: {profile_key}")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not (7 <= horizon <= 365):
        raise ValueError("El horizonte debe ser un entero entre 7 y 365 días hábiles.")

    h_int = int(horizon)
    with _streamlit_pipeline_lock:
        run_id = uuid.uuid4().hex[:8]
        set_current_run_id(run_id)
        logs: list[str] = []

        def _record_log(msg: str) -> None:
            ts = datetime.now().strftime("%H:%M:%S")
            line = f"[{ts}] [run_id={run_id}] {msg}"
            logs.append(line)
            if log_callback is not None:
                log_callback(line)

        try:
            cfg = get_settings()
            seed = int(cfg.global_seed)
            profile = MODEL_PORTFOLIO_PROFILES[profile_key]
            needs_tf, needs_torch = _determine_dl_seed_flags(profile["models"])
            set_global_seed(seed, seed_tensorflow=needs_tf, seed_torch=needs_torch)

            _record_log(f"Iniciando motor Tasa TAB AutoML v3.1 ({profile['label']}) para h={h_int} días hábiles...")

            target_csv = resolve_csv_path()
            df_tab = get_tab_data(csv_path=target_csv)
            tail_window = int(cfg.tail_window)
            df_tab_window = df_tab if h_int >= 90 else df_tab.tail(tail_window)

            if len(df_tab_window) > 0 and hasattr(df_tab_window.index.min(), "year"):
                start_year = max(2010, int(df_tab_window.index.min().year) - 1)
            else:
                start_year = int(cfg.exo_start_year)

            exogenous_degraded = False
            try:
                df_exo = external_api_mod.get_exogenous_data(start_year=start_year)
                if df_exo is None or df_exo.empty or bool(df_exo.attrs.get("exogenous_degraded", False)):
                    exogenous_degraded = True
                    if df_exo is None:
                        df_exo = pd.DataFrame()
            except Exception as exc:
                logger.warning("Fallo consultando mindicador.cl (%s); degradando a modo univariado.", exc)
                df_exo = pd.DataFrame()
                exogenous_degraded = True

            if exogenous_degraded:
                _record_log("⚠️ Variables exógenas (mindicador.cl) en modo degradado; operando con respaldo univariado.")
            else:
                _record_log(f"Variables macroeconómicas TPM e IPC acopladas desde {start_year} (rezago IPC=14 días).")

            eda_report = run_eda(df_tab_window, df_exo)
            df_feats = build_features(df_tab_window, df_exo)

            torneo = run_automl_tournament(
                df_feats,
                horizon=h_int,
                timeout=int(timeout),
                log_callback=_record_log,
                seed=seed,
                include_models=profile["models"],
                max_workers=int(profile["max_workers"]),
            )
            _record_log(f"Torneo finalizado. Ganador: {torneo['winner']} (MAE CV: {torneo['winner_metrics']['mae']:.4f}).")

            return {
                "run_id": run_id,
                "horizon": h_int,
                "profile_key": profile_key,
                "profile_label": profile["label"],
                "records_total": int(len(df_tab)),
                "last_date": pd.Timestamp(df_tab.index.max()).strftime("%Y-%m-%d"),
                "last_rate": float(df_tab["Tasa_TAB"].iloc[-1]),
                "exogenous_degraded": exogenous_degraded,
                "eda": eda_report,
                "automl": torneo,
                "logs": logs[-500:],
            }
        finally:
            set_current_run_id("-")
            gc.collect()

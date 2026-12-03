import copy
import hashlib
import json
import logging
import math
import os
import threading
from typing import Callable, Optional

import pandas as pd

from backend.config import get_settings
from backend.data.ingestion import get_tab_data
from backend.utils.file_io import atomic_write_json, backup_corrupt_file

logger = logging.getLogger(__name__)

MAX_UI_LOGS = 500
PIPELINE_VERSION = "v2.0"


class PipelineStateManager:
    """Gestor de estado en memoria sincronizado mediante RLock para el pipeline AutoML."""

    def __init__(self, max_ui_logs: int = MAX_UI_LOGS) -> None:
        self._state_lock = threading.RLock()
        self.max_ui_logs = max(1, int(max_ui_logs))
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
            logs = self._state["logs"]
            logs.append(formatted_msg)
            if len(logs) > self.max_ui_logs:
                self._state["logs"] = logs[-self.max_ui_logs :]

    def set_exogenous_degraded(self, degraded: bool) -> None:
        with self._state_lock:
            self._state["exogenous_degraded"] = bool(degraded)

    def try_start_run(self, horizon: int) -> bool:
        with self._state_lock:
            if self._state["status"] == "running":
                return False
            self._state["status"] = "running"
            self._state["active_horizon"] = int(horizon)
            self._state["logs"] = []
            self._state["exogenous_degraded"] = False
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
            self._state["exogenous_degraded"] = False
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
                self._state["exogenous_degraded"] = False
                return int(next_horizon)
            return None

    def set_running(self, horizon: int, reset_logs: bool = False) -> None:
        with self._state_lock:
            self._state["status"] = "running"
            self._state["active_horizon"] = int(horizon)
            self._state["exogenous_degraded"] = False
            if reset_logs:
                self._state["logs"] = []

    def set_eda(self, eda_report: dict) -> None:
        with self._state_lock:
            self._state["eda"] = copy.deepcopy(eda_report)

    def set_completed(
        self,
        eda: dict,
        automl: dict,
        cache_signature: Optional[str],
        horizon: int,
        exogenous_degraded: bool = False,
    ) -> None:
        with self._state_lock:
            self._state["eda"] = copy.deepcopy(eda)
            self._state["automl"] = copy.deepcopy(automl)
            self._state["cache_signature"] = cache_signature
            self._state["active_horizon"] = int(horizon)
            self._state["exogenous_degraded"] = bool(exogenous_degraded)
            self._state["status"] = "completed"

    def set_error(self) -> None:
        with self._state_lock:
            self._state["status"] = "error"

    def restore_from_cache(
        self,
        cached_entry: dict,
        cache_signature: str,
        horizon: int,
        extend_logs: bool = False,
    ) -> None:
        with self._state_lock:
            self._state["eda"] = copy.deepcopy(cached_entry.get("eda"))
            self._state["automl"] = copy.deepcopy(cached_entry.get("automl"))
            cached_logs = copy.deepcopy(cached_entry.get("logs", []))
            if extend_logs:
                self._state["logs"].extend(cached_logs)
            else:
                self._state["logs"] = cached_logs
            if len(self._state["logs"]) > self.max_ui_logs:
                self._state["logs"] = self._state["logs"][-self.max_ui_logs :]
            self._state["cache_signature"] = cache_signature
            self._state["active_horizon"] = int(horizon)
            self._state["exogenous_degraded"] = bool(cached_entry.get("exogenous_degraded", False))
            self._state["status"] = "completed"

    def reset_idle(self, logs: Optional[list[str]] = None, active_horizon: Optional[int] = None) -> None:
        with self._state_lock:
            self._state["status"] = "idle"
            self._state["eda"] = None
            self._state["automl"] = None
            self._state["logs"] = list(logs)[-self.max_ui_logs :] if logs is not None else []
            self._state["cache_signature"] = None
            self._state["exogenous_degraded"] = False
            if active_horizon is not None:
                self._state["active_horizon"] = int(active_horizon)
            self._data_signature_base = None
            self._cache_invalidated = False
            self.retrain_pending = False
            self.pending_horizon = None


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


def compute_tab_signature(
    df_tab: pd.DataFrame,
    pipeline_version: str = PIPELINE_VERSION,
) -> str:
    """Calcula el SHA-256 determinista del contenido efectivo de df_tab."""
    hasher = hashlib.sha256()
    hasher.update(f"pipeline:{pipeline_version}|".encode("utf-8"))
    _hash_dataframe_content(hasher, "tab", df_tab)
    return hasher.hexdigest()


def compute_data_signature_base(
    df_tab: pd.DataFrame,
    df_exo: Optional[pd.DataFrame] = None,
    pipeline_version: str = PIPELINE_VERSION,
) -> str:
    """Calcula la firma SHA-256 determinista sobre (df_tab, df_exo, PIPELINE_VERSION)."""
    hasher = hashlib.sha256()
    hasher.update(f"pipeline:{pipeline_version}|".encode("utf-8"))
    _hash_dataframe_content(hasher, "tab", df_tab)
    _hash_dataframe_content(hasher, "exo", df_exo)
    return hasher.hexdigest()


class CacheService:
    """Servicio encargado de estado en memoria, firmas SHA-256 y caché en disco."""

    def __init__(
        self,
        state_manager: Optional[PipelineStateManager] = None,
        cache_path_resolver: Optional[Callable[[], str]] = None,
        tab_loader: Optional[Callable[[], pd.DataFrame]] = None,
        pipeline_version_resolver: Optional[Callable[[], str]] = None,
    ) -> None:
        self.state_manager = state_manager or PipelineStateManager()
        self._cache_path_resolver = cache_path_resolver or (lambda: str(get_settings().cache_file_path))
        self._tab_loader = tab_loader or get_tab_data
        self._pipeline_version_resolver = pipeline_version_resolver or (lambda: PIPELINE_VERSION)
        self._cache_lock = threading.RLock()

    def _cache_path(self) -> str:
        return str(self._cache_path_resolver())

    def load_results_cache(self) -> dict:
        """Carga el caché persistente de torneos desde disco de forma thread-safe."""
        cache_path = self._cache_path()
        with self._cache_lock:
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, "r", encoding="utf-8") as f:
                        return json.load(f)
                except json.JSONDecodeError as e:
                    logger.warning("Caché corrupto detectado, generando respaldo: %s", e)
                    backup_corrupt_file(cache_path)
                    return {}
                except Exception as e:
                    logger.error("Error cargando caché de AutoML en disco: %s", e)
            return {}

    def save_results_cache(self, cache: dict) -> None:
        """Guarda el caché persistente de torneos en disco de forma atómica y thread-safe."""
        cache_path = self._cache_path()
        with self._cache_lock:
            try:
                atomic_write_json(cache_path, cache, indent=2, ensure_ascii=False)
            except Exception as e:
                logger.error("Error guardando caché de AutoML en disco: %s", e)

    def compute_tab_signature(self, df_tab: pd.DataFrame) -> str:
        return compute_tab_signature(df_tab, pipeline_version=self._pipeline_version_resolver())

    def compute_data_signature_base(
        self,
        df_tab: pd.DataFrame,
        df_exo: Optional[pd.DataFrame] = None,
    ) -> str:
        return compute_data_signature_base(
            df_tab,
            df_exo,
            pipeline_version=self._pipeline_version_resolver(),
        )

    def get_data_signature_base(self) -> Optional[str]:
        """
        Obtiene la firma base desde memoria o metadatos en caché de disco sin realizar
        llamadas HTTP externas salientes ni cachear errores transitorios.
        """
        cached_sig = self.state_manager.get_data_signature_base()
        if cached_sig is not None:
            return cached_sig
        if self.state_manager.is_cache_invalidated():
            return None

        cache = self.load_results_cache()
        active_h = str(self.state_manager.get_active_horizon())
        entry = cache.get(active_h)
        if isinstance(entry, dict) and entry.get("data_signature_base"):
            tab_sig = entry.get("tab_signature")
            if tab_sig:
                try:
                    if self.compute_tab_signature(self._tab_loader()) != tab_sig:
                        return None
                except Exception:
                    return None
            sig = str(entry["data_signature_base"])
            self.state_manager.set_data_signature_base(sig)
            return sig
        return None

    def get_status_snapshot(self) -> dict:
        return self.state_manager.get_status_snapshot()

    def resolve_status_for_horizon(self, horizon: Optional[int] = None) -> dict:
        """Resuelve el estado actual para el horizonte solicitado usando el caché sin I/O externo."""
        snap = self.state_manager.get_status_snapshot()
        if snap["status"] == "running":
            return snap

        if horizon is not None:
            self.state_manager.set_active_horizon(horizon)
            sig_base = self.get_data_signature_base()
            sig = f"{sig_base}_{horizon}" if sig_base else None

            if sig and snap["cache_signature"] == sig and snap["automl"] is not None:
                snap["active_horizon"] = horizon
                return snap

            if sig:
                cache = self.load_results_cache()
                horizon_str = str(horizon)
                if horizon_str in cache:
                    cached_entry = cache[horizon_str]
                    if cached_entry.get("cache_signature") == sig:
                        self.state_manager.restore_from_cache(
                            cached_entry, sig, horizon, extend_logs=False
                        )
                        return self.state_manager.get_status_snapshot()

            self.state_manager.reset_idle(
                logs=[f"Sin proyección entrenada en caché para {horizon} días con los datos actuales."],
                active_horizon=horizon,
            )
            return self.state_manager.get_status_snapshot()

        return snap

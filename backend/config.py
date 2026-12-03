from contextvars import ContextVar
import logging
import os
from pathlib import Path
import tempfile
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

_run_id_ctx: ContextVar[str] = ContextVar("tab_run_id", default="-")
_active_run_id: str = "-"


def set_current_run_id(run_id: str) -> None:
    """Fija el run_id actual en contexto y respaldo para hilos trabajadores."""
    global _active_run_id
    clean_id = (run_id or "-").strip() or "-"
    _active_run_id = clean_id
    _run_id_ctx.set(clean_id)


def get_current_run_id() -> str:
    """Retorna el run_id activo del contexto o el último run_id registrado."""
    ctx_val = _run_id_ctx.get()
    if ctx_val and ctx_val != "-":
        return ctx_val
    return _active_run_id or "-"


class RunIdFilter(logging.Filter):
    """Inyecta el campo run_id en cada LogRecord para trazabilidad estructurada."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "run_id") or not record.run_id:
            record.run_id = get_current_run_id()
        return True


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configura logging estructurado con formato estándar y RunIdFilter sin duplicar handlers."""
    backend_logger = logging.getLogger("backend")
    backend_logger.setLevel(level)

    has_run_id_filter = any(isinstance(f, RunIdFilter) for f in backend_logger.filters)
    if not has_run_id_filter:
        backend_logger.addFilter(RunIdFilter())

    if not backend_logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        handler.addFilter(RunIdFilter())
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | run_id=%(run_id)s | %(message)s"
            )
        )
        backend_logger.addHandler(handler)
        backend_logger.propagate = True

    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if not any(isinstance(f, RunIdFilter) for f in handler.filters):
            handler.addFilter(RunIdFilter())

    return backend_logger


class Settings(BaseSettings):
    """Configuración centralizada 12-Factor del motor Tasa TAB AutoML."""

    model_config = SettingsConfigDict(env_prefix="TAB_", extra="ignore")

    data_dir: Optional[Path] = None
    csv_path: Optional[Path] = None
    cache_file_path: Optional[Path] = None
    history_file_path: Optional[Path] = None
    registry_file_path: Optional[Path] = None
    downloads_dir: Optional[Path] = None
    runtime_dir: Path = Field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "tab_automl_runtime"
    )

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    api_key: Optional[str] = None
    enable_background_watcher: bool = True

    default_horizon: int = 30
    tail_window: int = 1000
    exo_start_year: int = 2023
    watcher_local_interval_sec: float = 10.0
    watcher_web_interval_sec: float = 3600.0
    tournament_timeout_sec: int = 300
    global_seed: int = 42
    max_ui_logs: int = 500
    max_history_entries: int = 200

    def model_post_init(self, __context) -> None:
        base_dir = Path(self.data_dir) if self.data_dir is not None else PROJECT_ROOT

        if self.csv_path is None:
            self.csv_path = base_dir / "Tasa TAB UF 360 .csv"
        if self.cache_file_path is None:
            self.cache_file_path = base_dir / "automl_results_cache.json"
        if self.history_file_path is None:
            self.history_file_path = base_dir / "automl_history.json"
        if self.registry_file_path is None:
            self.registry_file_path = base_dir / "processed_downloads.json"

        if self.downloads_dir is None:
            cbf_env = (os.environ.get("CBF_DOWNLOADS_DIR") or "").strip()
            if cbf_env:
                self.downloads_dir = Path(cbf_env)

        # Compatibilidad con ENABLE_BACKGROUND_WATCHER sin prefijo TAB_
        if "TAB_ENABLE_BACKGROUND_WATCHER" not in os.environ:
            legacy_watcher = os.environ.get("ENABLE_BACKGROUND_WATCHER")
            if legacy_watcher is not None:
                self.enable_background_watcher = legacy_watcher.strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }

    @property
    def cors_origins_list(self) -> list[str]:
        raw = (self.cors_origins or "").strip()
        if not raw:
            return list(DEFAULT_CORS_ORIGINS)
        origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
        return origins or list(DEFAULT_CORS_ORIGINS)

    @property
    def catboost_train_dir(self) -> Path:
        return Path(self.runtime_dir) / "catboost_info"

    @property
    def lightning_root_dir(self) -> Path:
        return Path(self.runtime_dir) / "lightning_logs"


def get_settings() -> Settings:
    """Construye una instancia fresca de Settings desde las variables de entorno actuales."""
    return Settings()


settings = get_settings()

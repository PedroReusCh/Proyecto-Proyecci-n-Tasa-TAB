from datetime import datetime
import inspect
import logging
import threading
from typing import Any, Callable, Optional
import uuid

from fastapi import BackgroundTasks
import pandas as pd

from backend.automl.orchestrator import get_tournament_history, run_automl_tournament
from backend.config import Settings, get_settings, set_current_run_id
from backend.data.external_api import get_exogenous_data
from backend.data.ingestion import get_tab_data
from backend.services.cache_service import CacheService
from backend.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)


def _accepts_kwarg(func: Callable[..., Any], kwarg_name: str) -> bool:
    """Verifica si una función o mock acepta un argumento por nombre o **kwargs."""
    try:
        params = inspect.signature(func).parameters
        if kwarg_name in params:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def _default_run_eda(df_tab: pd.DataFrame, df_exo: Optional[pd.DataFrame] = None) -> dict:
    from backend.eda.exploratory import run_eda as _run_eda

    return _run_eda(df_tab, df_exo)


def _default_build_features(df_tab: pd.DataFrame, df_exo: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    from backend.features.engineering import build_features as _build_features

    return _build_features(df_tab, df_exo)


class PipelineService:
    """Servicio de orquestación del pipeline AutoML con exclusión mutua y trazabilidad run_id."""

    def __init__(
        self,
        cache_service: CacheService,
        settings_provider: Callable[[], Settings] = get_settings,
        tab_loader: Callable[[], pd.DataFrame] = get_tab_data,
        exo_loader: Callable[..., pd.DataFrame] = get_exogenous_data,
        eda_runner: Callable[[pd.DataFrame, Optional[pd.DataFrame]], dict] = _default_run_eda,
        feature_builder: Callable[[pd.DataFrame, Optional[pd.DataFrame]], pd.DataFrame] = _default_build_features,
        tournament_runner: Callable[..., dict] = run_automl_tournament,
        history_loader: Callable[[], list] = get_tournament_history,
        seed_setter: Callable[[int], None] = set_global_seed,
    ) -> None:
        self.cache_service = cache_service
        self._settings_provider = settings_provider
        self._tab_loader = tab_loader
        self._exo_loader = exo_loader
        self._eda_runner = eda_runner
        self._feature_builder = feature_builder
        self._tournament_runner = tournament_runner
        self._history_loader = history_loader
        self._seed_setter = seed_setter
        self._training_lock = threading.Lock()

    def add_log(self, message: str) -> None:
        """Registra el mensaje en logging estructurado (con run_id) y en el buffer UI acotado."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_msg = f"[{timestamp}] {message}"
        logger.info("%s", message)
        self.cache_service.state_manager.add_log(formatted_msg)

    def _run_single_pipeline(self, horizon: int) -> None:
        """Ejecuta una corrida individual del pipeline AutoML para el horizonte indicado."""
        run_id = uuid.uuid4().hex[:8]
        set_current_run_id(run_id)
        sm = self.cache_service.state_manager

        try:
            cfg = self._settings_provider()
            seed = int(cfg.global_seed)
            self._seed_setter(seed)
            sm.set_running(horizon, reset_logs=True)

            self.add_log(
                f"Iniciando Pipeline de Ingesta y Procesamiento de Datos (run_id={run_id})..."
            )

            # 1. Ingesta
            self.add_log("Cargando serie histórica de Tasa TAB desde CSV...")
            df_tab = self._tab_loader()
            tail_window = int(cfg.tail_window)
            df_tab_window = df_tab if horizon >= 90 else df_tab.tail(tail_window)

            if len(df_tab_window) > 0 and hasattr(df_tab_window.index.min(), "year"):
                start_year = max(2010, int(df_tab_window.index.min().year) - 1)
            else:
                start_year = int(cfg.exo_start_year)

            self.add_log(
                f"Consultando variables exógenas (TPM e IPC) desde {start_year} a través de micro-scrapers..."
            )
            exogenous_degraded = False
            try:
                df_exo = self._exo_loader(start_year=start_year)
                if df_exo is None:
                    df_exo = pd.DataFrame()
                    exogenous_degraded = True
                elif bool(df_exo.attrs.get("exogenous_degraded", False)):
                    exogenous_degraded = True
                elif df_exo.empty:
                    exogenous_degraded = True
            except Exception as exo_exc:
                logger.warning(
                    "Error consultando variables exógenas en mindicador.cl (%s); operando en modo degradado.",
                    exo_exc,
                )
                df_exo = pd.DataFrame()
                exogenous_degraded = True

            sig_base: Optional[str] = None
            tab_sig: Optional[str] = None
            sig: Optional[str] = None
            horizon_str = str(horizon)
            cache: dict = {}

            if exogenous_degraded:
                sm.set_exogenous_degraded(True)
                self.add_log(
                    "⚠️ [Exógenas] Falla en mindicador.cl; se degrada a modo univariado sin cachear firma."
                )
            else:
                sig_base = self.cache_service.compute_data_signature_base(df_tab, df_exo)
                tab_sig = self.cache_service.compute_tab_signature(df_tab)
                sm.set_data_signature_base(sig_base)
                sig = f"{sig_base}_{horizon}"

                cache = self.cache_service.load_results_cache()
                if horizon_str in cache and cache[horizon_str].get("cache_signature") == sig:
                    logger.info("Cache hit para horizonte=%s firma=%s", horizon, sig)
                    cached_entry = cache[horizon_str]
                    sm.restore_from_cache(cached_entry, sig, horizon, extend_logs=False)
                    return

            # 2. EDA
            self.add_log("Ejecutando Análisis Exploratorio de Datos (EDA) y pruebas de estacionariedad...")
            eda_report = self._eda_runner(df_tab_window, df_exo)
            sm.set_eda(eda_report)

            # 3. Features
            self.add_log("Aplicando Ingeniería de Características (rezagos de 1, 7 y 30 días, medias móviles)...")
            df_feats = self._feature_builder(df_tab_window, df_exo)

            # 4. Torneo AutoML
            self.add_log(
                f"Lanzando torneo de competencia AutoML concurrente (Horizonte de proyección: {horizon} días)..."
            )
            t_kwargs: dict[str, Any] = {
                "horizon": horizon,
                "log_callback": self.add_log,
            }
            if _accepts_kwarg(self._tournament_runner, "seed"):
                t_kwargs["seed"] = seed
            if _accepts_kwarg(self._tournament_runner, "timeout"):
                t_kwargs["timeout"] = int(cfg.tournament_timeout_sec)

            torneo = self._tournament_runner(df_feats, **t_kwargs)

            sm.set_completed(
                eda_report,
                torneo,
                sig,
                horizon,
                exogenous_degraded=exogenous_degraded,
            )
            self.add_log("Pipeline AutoML v3.0 finalizado con éxito absoluto. Resultados listos.")

            if not exogenous_degraded and sig is not None:
                snap = sm.get_status_snapshot()
                cache[horizon_str] = {
                    "cache_signature": sig,
                    "data_signature_base": sig_base,
                    "tab_signature": tab_sig,
                    "exogenous_degraded": False,
                    "eda": snap["eda"],
                    "automl": snap["automl"],
                    "logs": snap["logs"],
                }
                self.cache_service.save_results_cache(cache)

        except Exception as e:
            logger.exception("Error crítico ejecutando el pipeline AutoML: %s", e)
            sm.set_error()
            self.add_log(f"🚨 ERROR CRÍTICO en el pipeline: {str(e)}")
        finally:
            set_current_run_id("-")

    def execute_pipeline(self, horizon: int) -> None:
        """Ejecuta el pipeline con exclusión mutua (_training_lock) y procesa reentrenamientos pendientes."""
        with self._training_lock:
            current_horizon = horizon
            while True:
                self._run_single_pipeline(current_horizon)
                next_horizon = self.cache_service.state_manager.consume_pending_retrain()
                if next_horizon is None:
                    break
                current_horizon = next_horizon

    def trigger_retrain(
        self,
        horizon: Optional[int] = None,
        background_tasks: Optional[BackgroundTasks] = None,
    ) -> bool:
        """Coordina solicitudes de reentrenamiento respetando exclusión mutua y pending_horizon."""
        sm = self.cache_service.state_manager
        target_horizon = horizon if horizon is not None else sm.get_active_horizon()
        should_launch = sm.schedule_or_mark_retrain(target_horizon)
        if not should_launch:
            self.add_log(
                f"⏳ [Reentrenamiento] Torneo en curso. Se encola reentrenamiento pendiente para horizonte {target_horizon} días."
            )
            return False

        if background_tasks is not None:
            background_tasks.add_task(self.execute_pipeline, target_horizon)
        else:
            self.execute_pipeline(target_horizon)
        return True

    def try_start(
        self,
        horizon: int,
        background_tasks: Optional[BackgroundTasks] = None,
    ) -> dict[str, Any]:
        """Intenta adquirir el estado running atómicamente y programar el torneo."""
        sm = self.cache_service.state_manager
        if not sm.try_start_run(horizon):
            return {
                "message": "El entrenamiento ya esta en curso.",
                "started": False,
                "horizon": sm.get_active_horizon(),
            }

        if background_tasks is not None:
            background_tasks.add_task(self.execute_pipeline, horizon)
        return {
            "message": f"Competencia AutoML (horizonte: {horizon} dias) iniciada en segundo plano.",
            "started": True,
            "horizon": horizon,
        }

    def get_history(self) -> list:
        """Retorna el historial persistido de torneos."""
        return self._history_loader()

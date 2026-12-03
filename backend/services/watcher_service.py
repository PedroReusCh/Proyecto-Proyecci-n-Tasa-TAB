import logging
import os
import threading
import time
from typing import Callable, Optional

from backend.config import Settings, get_settings
from backend.data.ingestion_manager import (
    check_and_import_local_downloads,
    sync_cbf_historical_data_from_web,
)
from backend.services.cache_service import CacheService
from backend.services.pipeline_service import PipelineService

logger = logging.getLogger(__name__)


class WatcherService:
    """Servicio de vigilancia en segundo plano para Descargas locales e ingesta web CBF."""

    def __init__(
        self,
        pipeline_service: PipelineService,
        cache_service: CacheService,
        settings_provider: Callable[[], Settings] = get_settings,
        local_importer: Callable[[], tuple] = check_and_import_local_downloads,
        web_syncer: Callable[[], int] = sync_cbf_historical_data_from_web,
        retrain_trigger: Optional[Callable[..., bool]] = None,
    ) -> None:
        self.pipeline_service = pipeline_service
        self.cache_service = cache_service
        self._settings_provider = settings_provider
        self._local_importer = local_importer
        self._web_syncer = web_syncer
        self._retrain_trigger = retrain_trigger or pipeline_service.trigger_retrain
        self.stop_event: Optional[threading.Event] = None
        self.thread: Optional[threading.Thread] = None

    def is_alive(self) -> bool:
        """Indica si el hilo de vigilancia en segundo plano está activo."""
        return bool(self.thread is not None and self.thread.is_alive())

    def run_iteration(self, last_web_sync_time: float) -> float:
        """Ejecuta un ciclo de vigilancia local y web respetando el active_horizon actual."""
        cfg = self._settings_provider()
        sm = self.cache_service.state_manager
        web_interval = float(cfg.watcher_web_interval_sec)

        # 1. Monitoreo Local de Descargas
        try:
            file_path, net_added = self._local_importer()
            if file_path:
                if net_added > 0:
                    self.pipeline_service.add_log(
                        f"🔔 [Auto-Detector] Excel oficial de la CBF detectado en Descargas: '{os.path.basename(file_path)}'"
                    )
                    self.pipeline_service.add_log(
                        f"✅ [Auto-Detector] Se acoplaron e integraron con éxito {net_added} registros nuevos/actualizados."
                    )
                    sm.invalidate_cache()
                    self._retrain_trigger(sm.get_active_horizon())
                elif net_added == -1:
                    self.pipeline_service.add_log(
                        f"⚠️ [Auto-Detector] Archivo de la CBF '{os.path.basename(file_path)}' detectado en Descargas pero falló la importación."
                    )
        except Exception as e:
            logger.warning("Error en hilo de Auto-Detector Local: %s", e)

        # 2. Monitoreo Web de la CBF (cada watcher_web_interval_sec, por defecto 3600s)
        current_time = time.time()
        if current_time - last_web_sync_time >= web_interval:
            logger.info("Iniciando sincronización web automática de la CBF...")
            try:
                web_added = self._web_syncer()
                last_web_sync_time = current_time
                if web_added > 0:
                    self.pipeline_service.add_log(
                        "🔔 [Auto-Detector Web] Nueva data detectada y sincronizada directamente desde la CBF!"
                    )
                    self.pipeline_service.add_log(
                        f"✅ [Auto-Detector Web] Se acoplaron {web_added} registros nuevos directamente desde la web."
                    )
                    sm.invalidate_cache()
                    self._retrain_trigger(sm.get_active_horizon())
                else:
                    logger.info("Sincronización automática finalizada sin cambios detectados.")
            except Exception as e:
                logger.warning("Error en sincronización web automática en segundo plano: %s", e)
                last_web_sync_time = current_time - max(0.0, web_interval - 300.0)

        return last_web_sync_time

    def start(
        self,
        stop_event: Optional[threading.Event] = None,
        poll_interval: Optional[float] = None,
        initial_delay: float = 5.0,
    ) -> threading.Thread:
        """Lanza un hilo demonio cancelable que monitorea Descargas e ingesta web de la CBF."""
        event = stop_event if stop_event is not None else threading.Event()
        interval = (
            float(poll_interval)
            if poll_interval is not None
            else float(self._settings_provider().watcher_local_interval_sec)
        )

        def watcher_thread() -> None:
            if event.wait(initial_delay):
                return
            logger.info("Hilo de monitoreo de Descargas e Ingesta Web iniciado.")
            last_web_sync_time = 0.0

            while not event.is_set():
                last_web_sync_time = self.run_iteration(last_web_sync_time)
                if event.wait(interval):
                    break

        t = threading.Thread(target=watcher_thread, daemon=True, name="cbf-watcher")
        t.start()
        self.stop_event = event
        self.thread = t
        return t

    def stop(self, timeout: float = 5.0) -> None:
        """Detiene limpiamente el hilo de vigilancia si está en ejecución."""
        if self.stop_event is not None:
            self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=timeout)

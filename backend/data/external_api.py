import concurrent.futures
from datetime import datetime
import logging
import threading
import time
from typing import Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from backend.utils.schemas import ExogenousRowSchema

logger = logging.getLogger(__name__)

EXOGENOUS_REQUEST_TIMEOUT_SECONDS = 8
EXOGENOUS_CACHE_TTL_SECONDS = 1800  # 30 minutos

_ORIG_REQUESTS_GET = requests.get
_thread_local = threading.local()
_exo_cache_lock = threading.RLock()
_exo_cache: dict[tuple[int, int, int, int], tuple[float, pd.DataFrame]] = {}


def _create_http_session() -> requests.Session:
    """Crea una sesión HTTP con reintentos cortos para consultas a mindicador.cl."""
    session = requests.Session()
    retry = Retry(
        total=2,
        connect=2,
        read=1,
        backoff_factor=0.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _get_thread_session() -> requests.Session:
    """Retorna una sesión requests aislada por hilo trabajador."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = _create_http_session()
        _thread_local.session = session
    return session


def clear_exogenous_cache() -> None:
    """Limpia el caché TTL en memoria de series exógenas."""
    with _exo_cache_lock:
        _exo_cache.clear()


def fetch_indicator_year(
    indicator: str,
    year: int,
    timeout: int = EXOGENOUS_REQUEST_TIMEOUT_SECONDS,
    session: Optional[requests.Session] = None,
) -> list:
    """
    Extrae de forma síncrona la data de un indicador para un año específico desde mindicador.cl.
    """
    _thread_local.last_fetch_failed = False
    url = f"https://mindicador.cl/api/{indicator}/{year}"
    try:
        if session is not None:
            response = session.get(url, timeout=timeout)
        elif requests.get is not _ORIG_REQUESTS_GET:
            response = requests.get(url, timeout=timeout)
        else:
            response = _get_thread_session().get(url, timeout=timeout)

        if response.status_code == 200:
            data = response.json()
            return data.get("serie", [])
        _thread_local.last_fetch_failed = True
        logger.warning("Respuesta HTTP %s extrayendo %s del año %s.", response.status_code, indicator, year)
    except Exception as e:
        _thread_local.last_fetch_failed = True
        logger.warning("Error extrayendo %s del año %s: %s", indicator, year, e)
    return []


def build_exogenous_features(
    start_year: int = 2010,
    end_year: Optional[int] = None,
    ipc_publication_lag_days: int = 14,
) -> pd.DataFrame:
    """
    Extrae concurrentemente (ThreadPoolExecutor) y construye un DataFrame con variables
    macroeconómicas exógenas (TPM e IPC).
    Aplica un rezago causal configurable de publicación al IPC antes de resamplear a frecuencia diaria.
    """
    if end_year is None:
        end_year = datetime.now().year

    years = list(range(start_year, end_year + 1))
    tasks = [(ind, y) for ind in ("tpm", "ipc") for y in years]
    macro_data: dict[str, list[dict]] = {"tpm": [], "ipc": []}
    any_failure = False

    def _run_fetch(ind: str, yr: int) -> tuple[list, bool]:
        _thread_local.last_fetch_failed = False
        serie_res = fetch_indicator_year(ind, yr)
        return serie_res, bool(getattr(_thread_local, "last_fetch_failed", False))

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_map = {
                executor.submit(_run_fetch, ind, y): (ind, y)
                for ind, y in tasks
            }
            for fut in concurrent.futures.as_completed(future_map):
                ind, yr = future_map[fut]
                try:
                    serie, failed = fut.result()
                    if failed:
                        any_failure = True
                except Exception as exc:
                    any_failure = True
                    logger.warning("Fallo consultando %s (%s): %s", ind, yr, exc)
                    continue

                for item in serie:
                    date_str = str(item.get("fecha", ""))[:10]
                    val = item.get("valor")
                    try:
                        row_dict = {"Fecha": date_str, ind.upper(): val}
                        validated = ExogenousRowSchema(**row_dict)
                        macro_data[ind].append(
                            {
                                "Fecha": validated.Fecha,
                                ind.upper(): getattr(validated, ind.upper()),
                            }
                        )
                    except Exception:
                        continue

    df_tpm = pd.DataFrame(macro_data["tpm"])
    df_ipc = pd.DataFrame(macro_data["ipc"])

    if not df_tpm.empty:
        df_tpm["Fecha"] = pd.to_datetime(df_tpm["Fecha"])
        df_tpm = df_tpm.sort_values("Fecha").drop_duplicates(subset=["Fecha"]).set_index("Fecha")
        df_tpm = df_tpm.resample("D").ffill()

    if not df_ipc.empty:
        df_ipc["Fecha"] = pd.to_datetime(df_ipc["Fecha"])
        # Rezago causal de publicación: el IPC mensual se publica semanas después del día 1 del mes de referencia
        if ipc_publication_lag_days and ipc_publication_lag_days > 0:
            df_ipc["Fecha"] = df_ipc["Fecha"] + pd.Timedelta(days=int(ipc_publication_lag_days))
        df_ipc = df_ipc.sort_values("Fecha").drop_duplicates(subset=["Fecha"]).set_index("Fecha")
        df_ipc = df_ipc.resample("D").ffill()

    df_exogenous = df_tpm.join(df_ipc, how="outer") if not df_tpm.empty else df_ipc

    if not df_exogenous.empty:
        # Rellenar últimos datos vacíos propagando únicamente hacia adelante (sin look-ahead)
        df_exogenous = df_exogenous.ffill()

    df_exogenous.attrs["exogenous_degraded"] = bool(any_failure or (bool(tasks) and df_exogenous.empty))
    return df_exogenous


def get_cached_exogenous_data(
    start_year: int = 2010,
    ipc_publication_lag_days: int = 14,
    ttl_seconds: float = EXOGENOUS_CACHE_TTL_SECONDS,
) -> Optional[pd.DataFrame]:
    """Retorna datos exógenos desde el caché en memoria si existen y no han expirado (sin I/O de red)."""
    end_year = datetime.now().year
    cache_key = (int(start_year), int(end_year), int(ipc_publication_lag_days), id(requests.get))
    now = time.monotonic()
    with _exo_cache_lock:
        entry = _exo_cache.get(cache_key)
        if entry is not None:
            ts, cached_df = entry
            if (now - ts) < ttl_seconds:
                out = cached_df.copy()
                out.attrs["exogenous_degraded"] = False
                return out
            _exo_cache.pop(cache_key, None)
    return None


def get_exogenous_data(
    start_year: int = 2010,
    ipc_publication_lag_days: int = 14,
    ttl_seconds: float = EXOGENOUS_CACHE_TTL_SECONDS,
) -> pd.DataFrame:
    """Obtiene variables exógenas (TPM e IPC) con caché TTL en memoria."""
    cached = get_cached_exogenous_data(
        start_year=start_year,
        ipc_publication_lag_days=ipc_publication_lag_days,
        ttl_seconds=ttl_seconds,
    )
    if cached is not None:
        return cached

    end_year = datetime.now().year
    df = build_exogenous_features(
        start_year=start_year,
        end_year=end_year,
        ipc_publication_lag_days=ipc_publication_lag_days,
    )
    degraded = bool(df.attrs.get("exogenous_degraded", False))
    if not df.empty and not degraded:
        cache_key = (int(start_year), int(end_year), int(ipc_publication_lag_days), id(requests.get))
        with _exo_cache_lock:
            _exo_cache[cache_key] = (time.monotonic(), df.copy())
    return df


if __name__ == "__main__":
    logger.info("Extrayendo external data desde Mindicador...")
    df_exo = get_exogenous_data(2023)
    logger.info("Registros exógenos extraídos: %d", len(df_exo))

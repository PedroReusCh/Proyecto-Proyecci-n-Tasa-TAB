import os
import glob
import hashlib
import json
import logging
import math
from pathlib import Path
import tempfile
import threading
import re
from typing import Optional, Union
from urllib.parse import urljoin, urlparse
import httpx
import pandas as pd
from datetime import datetime
from backend.config import get_settings
from backend.data import ingestion as ingestion_mod
from backend.data.ingestion import _csv_lock
from backend.utils.schemas import TabRowSchema
from backend.utils.file_io import atomic_write_text, atomic_write_json, backup_corrupt_file

logger = logging.getLogger(__name__)

_DEFAULT_CSV_PATH = ingestion_mod._DEFAULT_CSV_PATH
CSV_PATH = _DEFAULT_CSV_PATH
_DEFAULT_REGISTRY_FILE = str(get_settings().registry_file_path)
PROCESSED_REGISTRY_FILE = _DEFAULT_REGISTRY_FILE
_registry_lock = threading.RLock()
ALLOWED_CBF_HOSTS = {"cbf.cl", "www.cbf.cl"}
MAX_CBF_EXCEL_BYTES = 25 * 1024 * 1024  # 25 MB


def _resolve_csv_path(csv_path: Optional[Union[str, Path]] = None) -> str:
    if csv_path is not None:
        return str(csv_path)
    if CSV_PATH != _DEFAULT_CSV_PATH:
        return CSV_PATH
    return ingestion_mod.resolve_csv_path()


def _resolve_registry_path(registry_path: Optional[Union[str, Path]] = None) -> str:
    if registry_path is not None:
        return str(registry_path)
    if PROCESSED_REGISTRY_FILE != _DEFAULT_REGISTRY_FILE:
        return PROCESSED_REGISTRY_FILE
    return str(get_settings().registry_file_path)


def validate_tab_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Valida y normaliza un DataFrame con columnas ['Fecha', 'Tasa_TAB'] usando TabRowSchema.
    Retorna (DataFrame válido, cantidad de filas descartadas).
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Fecha", "Tasa_TAB"]), 0

    work = df.copy()
    if "Fecha" not in work.columns or "Tasa_TAB" not in work.columns:
        raise ValueError("El DataFrame debe contener las columnas 'Fecha' y 'Tasa_TAB'.")

    # Normalizar fechas (soportando datetime, DD-MM-YYYY y YYYY-MM-DD)
    if not pd.api.types.is_datetime64_any_dtype(work["Fecha"]):
        parsed_dmy = pd.to_datetime(work["Fecha"], format="%d-%m-%Y", errors="coerce")
        missing_mask = parsed_dmy.isna()
        if missing_mask.any():
            parsed_iso = pd.to_datetime(work.loc[missing_mask, "Fecha"], errors="coerce")
            parsed_dmy = parsed_dmy.fillna(parsed_iso)
        work["Fecha"] = parsed_dmy

    # Normalizar tasa numérica (soportando coma decimal si viene como texto)
    if not pd.api.types.is_numeric_dtype(work["Tasa_TAB"]):
        work["Tasa_TAB"] = work["Tasa_TAB"].astype(str).str.replace(",", ".", regex=False)
    work["Tasa_TAB"] = pd.to_numeric(work["Tasa_TAB"], errors="coerce")

    total_rows = len(work)
    work = work.dropna(subset=["Fecha", "Tasa_TAB"])

    validated_rows = []
    for record in work.to_dict("records"):
        try:
            fecha_val = record["Fecha"]
            fecha_date = fecha_val.date() if hasattr(fecha_val, "date") else fecha_val
            tasa_val = float(record["Tasa_TAB"])
            row = TabRowSchema(Fecha=fecha_date, Tasa_TAB=tasa_val)
            validated_rows.append({"Fecha": pd.Timestamp(row.Fecha), "Tasa_TAB": float(row.Tasa_TAB)})
        except Exception:
            continue

    discarded = total_rows - len(validated_rows)
    if not validated_rows:
        return pd.DataFrame(columns=["Fecha", "Tasa_TAB"]), discarded

    return pd.DataFrame(validated_rows), discarded


def _resolve_downloads_dir(downloads_dir: Optional[str] = None) -> Optional[Path]:
    """
    Resuelve la carpeta de descargas de forma portable sin rutas personales hardcodeadas:
    1) parámetro explícito downloads_dir,
    2) Settings (TAB_DOWNLOADS_DIR / CBF_DOWNLOADS_DIR),
    3) Path.home() / 'Downloads' si existe.
    """
    if downloads_dir is not None and str(downloads_dir).strip():
        return Path(str(downloads_dir).strip())

    cfg_dir = get_settings().downloads_dir
    if cfg_dir is not None and str(cfg_dir).strip():
        return Path(cfg_dir)

    default_dir = Path.home() / "Downloads"
    if os.path.exists(str(default_dir)):
        return default_dir
    return None


def _compute_file_sha256(file_path: str | Path) -> str:
    """Calcula el hash SHA-256 binario completo de un archivo leyendo por bloques."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_and_import_local_downloads(
    downloads_dir: Optional[str] = None,
    csv_path: Optional[Union[str, Path]] = None,
    registry_path: Optional[Union[str, Path]] = None,
) -> tuple:
    """
    Escanea la carpeta de Descargas configurada (downloads_dir, TAB_DOWNLOADS_DIR, CBF_DOWNLOADS_DIR o ~/Downloads)
    buscando archivos que coincidan con 'Tasas-TAB-TADO-Historicas-*.xlsx'.
    Usa el hash SHA-256 binario del archivo en processed_downloads.json para evitar reimportar
    duplicados (incluso con distinto nombre/mtime) y procesa todos los archivos nuevos en orden
    cronológico ascendente (por mtime).
    Retorna (ultimo_archivo_procesado, total_net_added) o (None, 0) si no hay cambios.
    Si ocurre un error al procesar un archivo nuevo, retorna (ruta_archivo, -1).
    """
    target_dir = _resolve_downloads_dir(downloads_dir)
    if target_dir is None or not os.path.exists(str(target_dir)) or not os.path.isdir(str(target_dir)):
        return None, 0

    pattern = os.path.join(str(target_dir), "Tasas-TAB-TADO-Historicas-*.xlsx")
    files = glob.glob(pattern)
    if not files:
        return None, 0

    # Orden cronológico ascendente para que los archivos más recientes prevalezcan al final
    files.sort(key=lambda p: (os.path.getmtime(p), os.path.basename(p)))
    target_registry = _resolve_registry_path(registry_path)

    with _registry_lock:
        registry = {}
        if os.path.exists(target_registry):
            try:
                with open(target_registry, "r", encoding="utf-8") as f:
                    registry = json.load(f)
            except json.JSONDecodeError:
                backup_corrupt_file(target_registry)
                registry = {}
            except Exception:
                registry = {}

        last_processed_file = None
        total_net_added = 0

        for file_path in files:
            try:
                file_hash = _compute_file_sha256(file_path)
            except Exception as e:
                logger.error("Error calculando SHA-256 de '%s': %s", file_path, e)
                return file_path, -1

            if registry.get(file_hash):
                continue

            try:
                df = parse_cbf_excel(file_path)
                net_added = append_and_deduplicate(df, csv_path=csv_path)

                registry[file_hash] = True
                atomic_write_json(target_registry, registry, indent=4)

                last_processed_file = file_path
                total_net_added += int(net_added)
            except Exception as e:
                logger.error("Error procesando archivo detectado en Descargas: %s", e)
                return file_path, -1

        if last_processed_file is None:
            return None, 0
        return last_processed_file, total_net_added


def append_and_deduplicate(
    new_df: pd.DataFrame,
    return_discarded: bool = False,
    csv_path: Optional[Union[str, Path]] = None,
):
    """
    Combina nuevos datos con el archivo CSV histórico de forma thread-safe y atómica.
    Valida todas las filas nuevas con TabRowSchema, elimina registros duplicados de fecha
    conservando la versión más reciente del dato, ordena cronológicamente y guarda en el CSV.
    Retorna el número de nuevos registros netos agregados o actualizados (o tupla (net_added, discarded)
    si return_discarded=True).
    """
    target_csv = _resolve_csv_path(csv_path)
    with _csv_lock:
        if not os.path.exists(target_csv):
            raise FileNotFoundError(f"No se encontró el archivo histórico base en: {target_csv}")

        # 1. Cargar el histórico existente de forma robusta
        historical_df = pd.read_csv(target_csv, sep=';', decimal=',', encoding='utf-8')
        historical_df.columns = ['Fecha', 'Tasa_TAB']
        historical_df['Fecha'] = pd.to_datetime(historical_df['Fecha'], format='%d-%m-%Y', errors='coerce')
        historical_df['Tasa_TAB'] = pd.to_numeric(historical_df['Tasa_TAB'], errors='coerce')
        historical_df = historical_df.dropna(subset=['Fecha', 'Tasa_TAB'])

        # 2. Validar y asegurar tipos en los nuevos datos usando TabRowSchema
        new_df, discarded = validate_tab_dataframe(new_df)
        if discarded > 0:
            logger.warning("Se descartaron %d filas inválidas antes de escribir al CSV histórico.", discarded)
        if new_df.empty:
            return (0, discarded) if return_discarded else 0

        # 3. Concatenar: primero el histórico y luego la nueva data
        # Al eliminar duplicados de Fecha manteniendo 'last', el valor de la nueva data
        # prevalecerá sobre el histórico.
        combined = pd.concat([historical_df, new_df], ignore_index=True)

        # Asegurar orden cronológico para el deduplicado y guardado
        combined = combined.sort_values('Fecha')

        # Eliminar duplicados manteniendo el ÚLTIMO cargado (el nuevo)
        initial_count = len(historical_df)
        combined = combined.drop_duplicates(subset=['Fecha'], keep='last')
        final_count = len(combined)

        # 4. Formatear Fecha de vuelta a DD-MM-YYYY y guardar atómicamente
        output_df = combined.copy()
        output_df['Fecha'] = output_df['Fecha'].dt.strftime('%d-%m-%Y')

        csv_payload = output_df.to_csv(sep=';', decimal=',', index=False, encoding='utf-8')
        atomic_write_text(target_csv, csv_payload, encoding='utf-8')

        net_added = final_count - initial_count
        return (net_added, discarded) if return_discarded else net_added


def parse_cbf_excel(excel_path: str) -> pd.DataFrame:
    """
    Lee y procesa el archivo Excel oficial de la CBF (Chilean Benchmarks).
    Busca la columna de Fecha en C (index 2) y la columna J de TAB UF 360 Días (index 9).
    Los datos inician desde la fila 6 (index 5 de pandas).
    """
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"No se encontró el archivo Excel en: {excel_path}")

    # Leer el Excel completo sin cabeceras
    df = pd.read_excel(excel_path, header=None)

    # Los datos de la tasa e históricos inician desde la fila 6 (index 5)
    data_rows = df.iloc[5:]

    # Extraer las columnas index 2 (Fecha) e index 9 (TAB UF 360 Días)
    extracted = data_rows[[2, 9]].copy()
    extracted.columns = ['Fecha', 'Tasa_TAB']

    # Convertir formatos de manera segura
    extracted['Fecha'] = pd.to_datetime(extracted['Fecha'], errors='coerce')
    extracted['Tasa_TAB'] = pd.to_numeric(extracted['Tasa_TAB'], errors='coerce')

    # Descartar filas nulas
    extracted = extracted.dropna(subset=['Fecha', 'Tasa_TAB'])
    return extracted


def _validate_cbf_url(url: str) -> str:
    """Valida que la URL utilice estrictamente HTTPS y pertenezca a cbf.cl o www.cbf.cl (anti-SSRF)."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme != "https" or host not in ALLOWED_CBF_HOSTS:
        raise ValueError(
            f"URL bloqueada por política anti-SSRF: esquema o host no permitido ({scheme}://{host})."
        )
    return url


def _http_get_cbf_safely(
    client: httpx.Client,
    start_url: str,
    headers: dict,
    max_bytes: int | None = None,
    max_redirects: int = 5,
) -> httpx.Response:
    """Ejecuta GET validando esquema HTTPS y host permitido en la URL inicial y en cada redirección."""
    current_url = _validate_cbf_url(start_url)
    for _ in range(max_redirects + 1):
        response = client.get(current_url, headers=headers, follow_redirects=False)
        if response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("location") or response.headers.get("Location")
            if not location:
                raise RuntimeError("Redirección HTTP sin cabecera Location en portal CBF.")
            next_url = urljoin(current_url, location)
            current_url = _validate_cbf_url(next_url)
            continue

        if max_bytes is not None:
            content_length = response.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                raise ValueError("El archivo descargado desde CBF excede el límite máximo de 25 MB.")
            if len(response.content) > max_bytes:
                raise ValueError("El archivo descargado desde CBF excede el límite máximo de 25 MB.")

        return response

    raise RuntimeError("Demasiadas redirecciones al consultar el portal oficial de la CBF.")


def sync_cbf_historical_data_from_web(csv_path: Optional[Union[str, Path]] = None) -> int:
    """
    Se conecta al portal oficial de la CBF de manera multiplataforma vía httpx,
    valida estrictamente esquema HTTPS y dominio permitido (anti-SSRF),
    descarga el Excel histórico validando firma ZIP b'PK\\x03\\x04' y tamaño <= 25 MB,
    y acopla los datos con el CSV histórico original eliminando duplicados.
    """
    url = "https://cbf.cl/chilean-benchmarks/datos-historicos/?lang=es"
    chrome_ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

    header_strategies = [
        {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
        {"User-Agent": chrome_ua, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
        {"User-Agent": "Mozilla/5.0"},
    ]

    html = None
    last_error = None

    with httpx.Client(timeout=20.0, follow_redirects=False) as client:
        for idx, headers in enumerate(header_strategies, 1):
            try:
                resp = _http_get_cbf_safely(client, url, headers=headers)
                body = resp.text or ""
                if resp.status_code == 200 and body and "403 - Forbidden" not in body and "403 Forbidden" not in body:
                    html = body
                    break
                last_error = f"Estrategia {idx} retornó HTTP {resp.status_code}."
            except ValueError:
                raise
            except Exception as exc:
                last_error = f"Estrategia {idx} falló: {exc}"

    if not html:
        raise RuntimeError(
            f"No se pudo descargar el portal CBF tras intentar múltiples estrategias. Último error: {last_error}"
        )

    # Buscar enlace del Excel histórico en el HTML
    pattern = r'href="([^"]*Tasas-TAB-TADO-Historicas-[^"]+\.xlsx)"'
    match = re.search(pattern, html)
    if not match:
        raise ValueError(
            "No se pudo localizar el enlace de descarga del Excel de Tasas Históricas en el HTML de la CBF."
        )

    excel_url = urljoin(url, match.group(1))
    _validate_cbf_url(excel_url)

    excel_bytes = None
    last_dl_error = None
    with httpx.Client(timeout=40.0, follow_redirects=False) as client:
        for idx, headers in enumerate(header_strategies, 1):
            try:
                dl_resp = _http_get_cbf_safely(
                    client,
                    excel_url,
                    headers=headers,
                    max_bytes=MAX_CBF_EXCEL_BYTES,
                )
                if dl_resp.status_code == 200 and dl_resp.content:
                    excel_bytes = dl_resp.content
                    break
                last_dl_error = f"Estrategia {idx} retornó HTTP {dl_resp.status_code}."
            except ValueError:
                raise
            except Exception as exc:
                last_dl_error = f"Estrategia {idx} falló: {exc}"

    if excel_bytes is None:
        raise RuntimeError(
            f"Error al descargar el archivo Excel binario desde la CBF. Último error: {last_dl_error}"
        )

    if not excel_bytes.startswith(b"PK\x03\x04"):
        raise ValueError(
            "El archivo descargado desde CBF no posee una firma ZIP/Excel (.xlsx) válida."
        )

    temp_excel_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_excel:
            temp_excel_path = tmp_excel.name
            tmp_excel.write(excel_bytes)
            tmp_excel.flush()

        df = parse_cbf_excel(temp_excel_path)
        net_added = append_and_deduplicate(df, csv_path=csv_path)
        return net_added
    finally:
        if temp_excel_path and os.path.exists(temp_excel_path):
            try:
                os.remove(temp_excel_path)
            except OSError:
                pass

import logging
from pathlib import Path
import threading
from typing import Optional, Union

import pandas as pd

from backend.config import get_settings
from backend.utils.schemas import TabRowSchema

logger = logging.getLogger(__name__)

_DEFAULT_CSV_PATH = str(get_settings().csv_path)
CSV_PATH = _DEFAULT_CSV_PATH

# Lock dedicado para sincronizar lecturas y escrituras sobre el CSV histórico
_csv_lock = threading.RLock()


def resolve_csv_path(csv_path: Optional[Union[str, Path]] = None) -> str:
    """Resuelve la ruta del CSV histórico respetando parámetro explícito, monkeypatch o Settings."""
    if csv_path is not None:
        return str(csv_path)
    if CSV_PATH != _DEFAULT_CSV_PATH:
        return CSV_PATH
    return str(get_settings().csv_path)


def get_tab_data(csv_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Lee y limpia el archivo CSV histórico de la Tasa TAB UF 360 días.
    Retorna un DataFrame de Pandas estandarizado con la fecha única como índice temporal.
    """
    target_csv = resolve_csv_path(csv_path)
    with _csv_lock:
        if not Path(target_csv).exists():
            raise FileNotFoundError(f"No se encontró el archivo histórico en: {target_csv}")

        # Cargar CSV usando punto y coma, y parseando las comas europeas/latinas como decimales
        df = pd.read_csv(target_csv, sep=";", decimal=",", encoding="utf-8")

    # Estandarizar nombres de columnas
    if len(df.columns) < 2:
        raise ValueError(f"El CSV debe tener al menos 2 columnas. Detectadas: {df.columns.tolist()}")

    df.columns = ["Fecha", "Tasa_TAB"]

    # Convertir la columna Fecha a datetime de pandas para manipulación inicial
    df["Fecha"] = pd.to_datetime(df["Fecha"], format="%d-%m-%Y", errors="coerce")

    # Borrar filas con fechas o valores vacíos
    df = df.dropna(subset=["Fecha", "Tasa_TAB"])

    # --- Validación Pydantic ---
    records = df.to_dict("records")
    validated_data = []
    for record in records:
        try:
            record["Fecha"] = record["Fecha"].date()
            validated_row = TabRowSchema(**record)
            validated_data.append(validated_row.model_dump())
        except Exception:
            continue

    if not validated_data:
        raise ValueError("No se encontraron datos válidos tras la validación de esquemas.")

    df = pd.DataFrame(validated_data)
    # ---------------------------

    # Ordenar cronológicamente, fijar índice y deduplicar fechas (conservando la más reciente)
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values("Fecha")
    df = df.set_index("Fecha")
    df = df[~df.index.duplicated(keep="last")]

    return df


if __name__ == "__main__":
    df_loaded = get_tab_data()
    logger.info("Ingesta limpia completada. Registros: %d", len(df_loaded))

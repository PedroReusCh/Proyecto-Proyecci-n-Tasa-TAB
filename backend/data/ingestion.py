import os
import threading
import pandas as pd
from backend.utils.schemas import TabRowSchema

# Determinar la ruta base y el archivo
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV_PATH = os.path.join(BASE_DIR, "Tasa TAB UF 360 .csv")

# Lock dedicado para sincronizar lecturas y escrituras sobre el CSV histórico
_csv_lock = threading.RLock()


def get_tab_data() -> pd.DataFrame:
    """
    Lee y limpia el archivo CSV histórico de la Tasa TAB UF 360 días.
    Retorna un DataFrame de Pandas estandarizado con la fecha única como índice temporal.
    """
    with _csv_lock:
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"No se encontró el archivo histórico en: {CSV_PATH}")

        # Cargar CSV usando punto y coma, y parseando las comas europeas/latinas como decimales
        df = pd.read_csv(CSV_PATH, sep=';', decimal=',', encoding='utf-8')

    # Estandarizar nombres de columnas
    if len(df.columns) < 2:
        raise ValueError(f"El CSV debe tener al menos 2 columnas. Detectadas: {df.columns.tolist()}")

    df.columns = ['Fecha', 'Tasa_TAB']

    # Convertir la columna Fecha a datetime de pandas para manipulación inicial
    df['Fecha'] = pd.to_datetime(df['Fecha'], format='%d-%m-%Y', errors='coerce')

    # Borrar filas con fechas o valores vacíos
    df = df.dropna(subset=['Fecha', 'Tasa_TAB'])

    # --- Validación Pydantic ---
    records = df.to_dict('records')
    validated_data = []
    for record in records:
        try:
            record['Fecha'] = record['Fecha'].date()
            validated_row = TabRowSchema(**record)
            validated_data.append(validated_row.model_dump())
        except Exception:
            continue

    if not validated_data:
        raise ValueError("No se encontraron datos válidos tras la validación de esquemas.")

    df = pd.DataFrame(validated_data)
    # ---------------------------

    # Ordenar cronológicamente, fijar índice y deduplicar fechas (conservando la más reciente)
    df['Fecha'] = pd.to_datetime(df['Fecha'])
    df = df.sort_values('Fecha')
    df = df.set_index('Fecha')
    df = df[~df.index.duplicated(keep='last')]

    return df


if __name__ == "__main__":
    df = get_tab_data()
    print("Ingesta limpia completada. Registros:", len(df))
    print(df.head())

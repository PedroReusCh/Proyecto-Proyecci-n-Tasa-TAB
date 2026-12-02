import pandas as pd
import os
import threading
from backend.utils.schemas import TabRowSchema

# Determinar la ruta base y el archivo
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV_PATH = os.path.join(BASE_DIR, "Tasa TAB UF 360 .csv")

# Lock dedicado para sincronizar lecturas y escrituras sobre el CSV histórico
_csv_lock = threading.RLock()

def get_tab_data() -> pd.DataFrame:
    """
    Lee y limpia el archivo CSV histórico de la Tasa TAB UF 360 días.
    Retorna un DataFrame de Pandas estandarizado con la fecha como índice temporal.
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
    for i, record in enumerate(records):
        try:
            record['Fecha'] = record['Fecha'].date()
            validated_row = TabRowSchema(**record)
            validated_data.append(validated_row.model_dump())
        except Exception as e:
            # En producción podríamos usar logging formal
            # print(f"Fila {i} descartada por validación: {e}")
            continue
    
    if not validated_data:
        raise ValueError("No se encontraron datos válidos tras la validación de esquemas.")
        
    df = pd.DataFrame(validated_data)
    # ---------------------------
    
    # Ordenar cronológicamente y fijar como índice
    df['Fecha'] = pd.to_datetime(df['Fecha'])
    df = df.sort_values('Fecha')
    df.set_index('Fecha', inplace=True)
    
    # Rellenar posibles sub-vacíos con interpolación lineal leve
    df['Tasa_TAB'] = df['Tasa_TAB'].interpolate(method='linear')
    
    return df

if __name__ == "__main__":
    df = get_tab_data()
    print("Ingesta limpia completada. Registros:", len(df))
    print(df.head())

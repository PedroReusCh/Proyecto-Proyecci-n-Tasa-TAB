import requests
import pandas as pd
from datetime import datetime
import asyncio
from backend.utils.schemas import ExogenousRowSchema

async def fetch_indicator_year(indicator: str, year: int) -> list:
    """
    Extrae la data de un indicador para un año específico desde mindicador.cl.
    """
    url = f"https://mindicador.cl/api/{indicator}/{year}"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return data.get('serie', [])
    except Exception as e:
        print(f"Error extrayendo {indicator} del anio {year}: {e}")
    return []

async def build_exogenous_features(
    start_year: int = 2010,
    end_year: int = None,
    ipc_publication_lag_days: int = 14,
) -> pd.DataFrame:
    """
    Extrae concurrentemente y construye un DataFrame con variables macroeconómicas exógenas (TPM e IPC).
    Aplica un rezago causal configurable de publicación al IPC antes de resamplear a frecuencia diaria.
    """
    if end_year is None:
        end_year = datetime.now().year
    
    years = list(range(start_year, end_year + 1))
    
    # Diccionario para acoplar nuestras series
    macro_data = {'tpm': [], 'ipc': []}
    
    for ind in ['tpm', 'ipc']:
        for y in years:
            serie = await fetch_indicator_year(ind, y)
            for item in serie:
                date_str = item.get('fecha', '')[:10]
                val = item.get('valor')
                
                # Validación Pydantic por fila
                try:
                    # Construimos un dict compatible con ExogenousRowSchema
                    row_dict = {'Fecha': date_str, ind.upper(): val}
                    validated = ExogenousRowSchema(**row_dict)
                    macro_data[ind].append({'Fecha': validated.Fecha, f'{ind.upper()}': getattr(validated, ind.upper())})
                except Exception:
                    # Silenciosamente descartamos basura de la API
                    continue
    
    # Construir dataframes independientes
    df_tpm = pd.DataFrame(macro_data['tpm'])
    df_ipc = pd.DataFrame(macro_data['ipc'])
    
    if not df_tpm.empty:
        df_tpm['Fecha'] = pd.to_datetime(df_tpm['Fecha'])
        df_tpm = df_tpm.drop_duplicates(subset=['Fecha']).set_index('Fecha')
        # La TPM suele informarse pocos días al mes, la expandimos adelante
        df_tpm = df_tpm.resample('D').ffill()
        
    if not df_ipc.empty:
        df_ipc['Fecha'] = pd.to_datetime(df_ipc['Fecha'])
        # Rezago causal de publicación: el IPC mensual se publica semanas después del día 1 del mes de referencia
        if ipc_publication_lag_days and ipc_publication_lag_days > 0:
            df_ipc['Fecha'] = df_ipc['Fecha'] + pd.Timedelta(days=int(ipc_publication_lag_days))
        df_ipc = df_ipc.drop_duplicates(subset=['Fecha']).set_index('Fecha')
        df_ipc = df_ipc.resample('D').ffill()
    
    # Hacer merge externo de ambas variables
    df_exogenous = df_tpm.join(df_ipc, how='outer') if not df_tpm.empty else df_ipc
    
    if not df_exogenous.empty:
        # Rellenar últimos datos vacíos propagando únicamente hacia adelante (sin look-ahead)
        df_exogenous = df_exogenous.ffill()
    
    return df_exogenous

# Wrapper síncrono para ser consumido por las funciones de modelado sin cambiar el hilo
def get_exogenous_data(start_year: int = 2010, ipc_publication_lag_days: int = 14) -> pd.DataFrame:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        df = loop.run_until_complete(
            build_exogenous_features(start_year, ipc_publication_lag_days=ipc_publication_lag_days)
        )
    finally:
        loop.close()
    return df

if __name__ == "__main__":
    print("Extrayendo external data desde Mindicador...")
    df_exo = get_exogenous_data(2023)  # Prueba con 2023 en adelante para rapidez
    print(df_exo.tail())

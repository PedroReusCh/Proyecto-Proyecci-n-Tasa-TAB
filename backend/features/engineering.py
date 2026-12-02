import pandas as pd

def build_features(df_tab: pd.DataFrame, df_exo: pd.DataFrame = None, lag_list: list = [1, 7, 30]) -> pd.DataFrame:
    """
    Construye de forma autónoma el set de datos para Machine Learning multivariado.
    Combina la historia de Tasa TAB pre-ingresada, genera rezagos (lags) y medias 
    móviles (rolling windows), y acopla las variables exógenas extraídas.
    """
    df = df_tab.copy()
    
    # 1. Autoregresivos (Lags)
    for lag in lag_list:
        df[f'Tasa_TAB_lag_{lag}'] = df['Tasa_TAB'].shift(lag)
        
    # 2. Medias Móviles (Tendencias a corto y medio plazo)
    df['Rolling_Mean_7'] = df['Tasa_TAB'].rolling(window=7).mean()
    df['Rolling_Mean_30'] = df['Tasa_TAB'].rolling(window=30).mean()
    
    # 3. Volatilidad Dinámica (Desviación estándar de los últimos 30 días)
    df['Rolling_Std_30'] = df['Tasa_TAB'].rolling(window=30).std()
    
    # 4. Integración de variables exógenas
    if df_exo is not None and not df_exo.empty:
        # Acoplamos manteniendo solo los dias hábiles que teníamos en la Tasa_TAB
        df = df.join(df_exo, how='left')
        
    # Rellenar (forward fill) para las variables exógenas los feriados o fines de semana
    df.ffill(inplace=True)
    
    # Eliminar las filas iniciales (que contienen NA debido al lag 30)
    df.dropna(inplace=True)
    
    return df

if __name__ == "__main__":
    from ingestion import get_tab_data
    df = get_tab_data()
    df_engineered = build_features(df)
    print("Shape original:", df.shape)
    print("Shape post-arquitectura ML:", df_engineered.shape)
    print(df_engineered.head())

import pandas as pd


def build_features(df_tab: pd.DataFrame, df_exo: pd.DataFrame = None, lag_list: list = [1, 7, 30]) -> pd.DataFrame:
    """
    Construye de forma autónoma y estrictamente causal el conjunto de datos para
    Machine Learning multivariado. Combina la historia de Tasa TAB pre-ingresada,
    genera rezagos (lags) y estadísticos móviles rezagados en t-1 (sin fuga del
    valor contemporáneo), y acopla las variables exógenas aplicando relleno hacia
    adelante (ffill) exclusivamente sobre las columnas exógenas.
    """
    df = df_tab.copy()

    # 1. Autoregresivos (Lags estrictamente pasados)
    for lag in lag_list:
        df[f'Tasa_TAB_lag_{lag}'] = df['Tasa_TAB'].shift(lag)

    # 2. Medias Móviles causales (excluyen el valor contemporáneo mediante .shift(1))
    shifted_tab = df['Tasa_TAB'].shift(1)
    df['Rolling_Mean_7'] = shifted_tab.rolling(window=7).mean()
    df['Rolling_Mean_30'] = shifted_tab.rolling(window=30).mean()

    # 3. Volatilidad Dinámica causal (desviación estándar móvil de los 30 días previos)
    df['Rolling_Std_30'] = shifted_tab.rolling(window=30).std()

    # 4. Integración causal de variables exógenas
    if df_exo is not None and not df_exo.empty:
        exo_cols = [col for col in df_exo.columns if col != 'Tasa_TAB']
        # Acoplamos manteniendo solo los días hábiles presentes en la Tasa_TAB
        df = df.join(df_exo[exo_cols], how='left')
        if exo_cols:
            # Rellenar hacia adelante (ffill) únicamente columnas exógenas, nunca Tasa_TAB
            df[exo_cols] = df[exo_cols].ffill()

    # Eliminar filas iniciales sin ventana completa o con registros faltantes
    df = df.dropna()

    return df


if __name__ == "__main__":
    from ingestion import get_tab_data
    df = get_tab_data()
    df_engineered = build_features(df)
    print("Shape original:", df.shape)
    print("Shape post-arquitectura ML:", df_engineered.shape)
    print(df_engineered.head())

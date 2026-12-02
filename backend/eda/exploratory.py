import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf, pacf

def run_eda(df_tab: pd.DataFrame, df_exo: pd.DataFrame = None) -> dict:
    """
    Ejecuta el Análisis Exploratorio Automático.
    Genera métricas clave como:
    - Test de Estacionariedad (Dickey-Fuller)
    - Autocorrelaciones para recomendar rezagos
    - Correlaciones con las variables exógenas (si existen)
    """
    report = {}
    
    # 1. Test de Estacionariedad
    # H0: La serie tiene raíz unitaria (no es estacionaria)
    # H1: La serie es estacionaria
    series = df_tab['Tasa_TAB'].dropna()
    adf_result = adfuller(series)
    
    report['ADF_Statistic'] = float(adf_result[0])
    report['p_value'] = float(adf_result[1])
    report['is_stationary'] = bool(adf_result[1] < 0.05)
    
    # 2. Funciones de autocorrelación ACF/PACF a 30 días
    acf_values = acf(series, nlags=30)
    pacf_values = pacf(series, nlags=30)
    
    # Extraer los lags absolutos más fuertes omitiendo el lag 0 (que es 1.0)
    # Usamos pacf para encontrar la autocorrelación directa descontando pasos intermedios.
    strong_lags = []
    for i in range(1, 31):
        if abs(pacf_values[i]) > 0.15: # Umbral empírico de correlación significativa
            strong_lags.append({'lag': i, 'pacf_score': float(pacf_values[i])})
            
    report['recommended_lags'] = strong_lags
    
    # 3. Correlación Cruzada con Exógenas
    if df_exo is not None and not df_exo.empty:
        # Alineamos las fechas
        joined = df_tab.join(df_exo, how='inner').dropna()
        correlations = joined.corr()['Tasa_TAB'].to_dict()
        # Omitir la propia tasa
        correlations.pop('Tasa_TAB', None)
        report['exogenous_correlation'] = correlations
    else:
        report['exogenous_correlation'] = {}
        
    return report

if __name__ == "__main__":
    from ingestion import get_tab_data
    df = get_tab_data()
    print("Test EDA Rápido:")
    print(run_eda(df.tail(1000)))  # Test con últimos ~3 años

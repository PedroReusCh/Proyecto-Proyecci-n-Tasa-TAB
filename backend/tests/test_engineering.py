import pytest
import pandas as pd
import numpy as np
from backend.features.engineering import build_features

def test_build_features_without_exogenous():
    # Crear un DataFrame dummy de Tasa TAB con 50 días de datos
    dates = pd.date_range(start="2026-04-01", periods=50)
    df_tab = pd.DataFrame({"Tasa_TAB": np.linspace(5.0, 6.0, 50)}, index=dates)
    
    # Construir características sin variables exógenas
    df_engineered = build_features(df_tab, lag_list=[1, 7])
    
    # Deben haberse eliminado las primeras 30 filas debido a que Rolling_Mean_30 y Rolling_Std_30
    # requieren 30 días de ventana. Entonces quedan 50 - 29 = 21 filas (ya que a partir de la fila index 29 se tienen 30 días).
    # En pandas, la fila 30 (índice 29) es la primera que tiene datos no nulos para rolling 30.
    # Así, 50 - 29 = 21 filas.
    assert len(df_engineered) == 21
    
    # Verificar que las columnas clave existan
    expected_cols = [
        "Tasa_TAB", "Tasa_TAB_lag_1", "Tasa_TAB_lag_7", 
        "Rolling_Mean_7", "Rolling_Mean_30", "Rolling_Std_30"
    ]
    for col in expected_cols:
        assert col in df_engineered.columns

def test_build_features_with_exogenous():
    # Crear DataFrame de Tasa TAB con 40 días de datos
    dates = pd.date_range(start="2026-04-01", periods=40)
    df_tab = pd.DataFrame({"Tasa_TAB": np.linspace(5.0, 6.0, 40)}, index=dates)
    
    # Crear DataFrame de variables exógenas
    df_exo = pd.DataFrame({"TPM": [11.25] * 40, "IPC": [3.0] * 40}, index=dates)
    
    # Construir características con variables exógenas
    df_engineered = build_features(df_tab, df_exo, lag_list=[1])
    
    # Quedan 40 - 29 = 11 filas
    assert len(df_engineered) == 11
    
    # Verificar que existan las columnas exógenas
    assert "TPM" in df_engineered.columns
    assert "IPC" in df_engineered.columns
    # Comprobar que los valores coincidan
    assert df_engineered.iloc[0]["TPM"] == 11.25
    assert df_engineered.iloc[0]["IPC"] == 3.0

import pytest
import pandas as pd
import numpy as np
from backend.features.engineering import build_features


def test_build_features_without_exogenous():
    # Crear un DataFrame de prueba de Tasa TAB con 50 días de datos
    dates = pd.date_range(start="2026-04-01", periods=50)
    df_tab = pd.DataFrame({"Tasa_TAB": np.linspace(5.0, 6.0, 50)}, index=dates)

    # Construir características sin variables exógenas
    df_engineered = build_features(df_tab, lag_list=[1, 7])

    # Con .shift(1) estricto antes de rolling(window=30), las primeras 30 filas
    # (índices 0..29) tienen NA en Rolling_Mean_30 y Rolling_Std_30.
    # La fila de índice 30 es la primera válida, quedando 50 - 30 = 20 filas.
    assert len(df_engineered) == 20

    # Verificar que las columnas clave existan
    expected_cols = [
        "Tasa_TAB", "Tasa_TAB_lag_1", "Tasa_TAB_lag_7",
        "Rolling_Mean_7", "Rolling_Mean_30", "Rolling_Std_30"
    ]
    for col in expected_cols:
        assert col in df_engineered.columns

    # Verificar cálculo causal estricto en la primera fila válida (índice 30)
    first_row = df_engineered.iloc[0]
    assert np.isclose(first_row["Rolling_Mean_7"], df_tab["Tasa_TAB"].iloc[23:30].mean())
    assert np.isclose(first_row["Rolling_Mean_30"], df_tab["Tasa_TAB"].iloc[0:30].mean())
    assert np.isclose(first_row["Rolling_Std_30"], df_tab["Tasa_TAB"].iloc[0:30].std())


def test_build_features_with_exogenous():
    # Crear DataFrame de Tasa TAB con 40 días de datos
    dates = pd.date_range(start="2026-04-01", periods=40)
    df_tab = pd.DataFrame({"Tasa_TAB": np.linspace(5.0, 6.0, 40)}, index=dates)

    # Crear DataFrame de variables exógenas
    df_exo = pd.DataFrame({"TPM": [11.25] * 40, "IPC": [3.0] * 40}, index=dates)

    # Construir características con variables exógenas
    df_engineered = build_features(df_tab, df_exo, lag_list=[1])

    # Con .shift(1) estricto en ventana de 30, quedan 40 - 30 = 10 filas
    assert len(df_engineered) == 10

    # Verificar que existan las columnas exógenas
    assert "TPM" in df_engineered.columns
    assert "IPC" in df_engineered.columns
    # Comprobar que los valores coincidan
    assert df_engineered.iloc[0]["TPM"] == 11.25
    assert df_engineered.iloc[0]["IPC"] == 3.0


def test_build_features_zero_leakage_perturbation():
    # Crear serie de 60 días hábiles con variables exógenas
    dates = pd.bdate_range(start="2026-01-05", periods=60)
    rng = np.random.default_rng(42)
    tasa_values = 4.5 + np.cumsum(rng.normal(0.0, 0.05, size=60))
    df_tab = pd.DataFrame({"Tasa_TAB": tasa_values}, index=dates)
    df_exo = pd.DataFrame(
        {"TPM": np.full(60, 5.25), "IPC": np.linspace(0.2, 0.5, 60)},
        index=dates,
    )

    df_base = build_features(df_tab, df_exo, lag_list=[1, 7, 30])
    target_date = df_base.index[5]

    # Perturbar únicamente Tasa_TAB en la fila t sumando +10.0
    df_tab_perturbed = df_tab.copy()
    df_tab_perturbed.loc[target_date, "Tasa_TAB"] += 10.0
    df_perturbed = build_features(df_tab_perturbed, df_exo, lag_list=[1, 7, 30])

    # El objetivo en la fila t debe reflejar la perturbación, pero las predictoras X_t no
    assert np.isclose(
        df_perturbed.loc[target_date, "Tasa_TAB"],
        df_base.loc[target_date, "Tasa_TAB"] + 10.0,
    )
    predictor_cols = [col for col in df_base.columns if col != "Tasa_TAB"]
    max_abs_diff = float(
        (df_perturbed.loc[target_date, predictor_cols] - df_base.loc[target_date, predictor_cols])
        .abs()
        .max()
    )
    assert max_abs_diff == 0.0


def test_build_features_no_ffill_on_tasa_tab_only_exogenous():
    # Verificar que Tasa_TAB NO se imputa con ffill, mientras TPM e IPC sí se rellenan hacia adelante
    dates = pd.bdate_range(start="2026-01-05", periods=50)
    df_tab = pd.DataFrame({"Tasa_TAB": np.linspace(4.0, 5.0, 50)}, index=dates)
    df_tab.loc[dates[-1], "Tasa_TAB"] = np.nan

    df_exo = pd.DataFrame(
        {"TPM": np.full(50, 5.0), "IPC": np.full(50, 0.3)},
        index=dates,
    )
    # Simular hueco de publicación en variables exógenas en una fecha dentro del rango válido
    gap_date = dates[40]
    df_exo.loc[gap_date, ["TPM", "IPC"]] = np.nan

    df_engineered = build_features(df_tab, df_exo, lag_list=[1, 7])

    # La fila con Tasa_TAB == NaN NO debe haber sido rellenada con ffill ni retenida
    assert dates[-1] not in df_engineered.index
    # La fila con hueco exógeno sí debe conservarse e imputarse con ffill desde la fecha previa
    assert gap_date in df_engineered.index
    assert df_engineered.loc[gap_date, "TPM"] == 5.0
    assert df_engineered.loc[gap_date, "IPC"] == 0.3

    # También sin exógenas: Tasa_TAB == NaN no se imputa con ffill
    df_engineered_no_exo = build_features(df_tab, df_exo=None, lag_list=[1, 7])
    assert dates[-1] not in df_engineered_no_exo.index

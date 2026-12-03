import math
import warnings
from typing import Optional

import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf, pacf, kpss


def _sanitize_float(value) -> Optional[float]:
    """Convierte valores numéricos no finitos (NaN/Inf) a None para garantizar JSON estricto."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def run_eda(df_tab: pd.DataFrame, df_exo: pd.DataFrame = None) -> dict:
    """
    Ejecuta el Análisis Exploratorio Automático.
    Genera métricas clave como:
    - Tests de Estacionariedad (Dickey-Fuller Aumentado y KPSS) con recommended_d
    - Autocorrelaciones para recomendar rezagos
    - Correlaciones con las variables exógenas (si existen)
    """
    report: dict = {}

    if df_tab is None or df_tab.empty or "Tasa_TAB" not in df_tab.columns:
        return {
            "error": "El DataFrame de entrada no contiene la columna 'Tasa_TAB' o está vacío.",
            "ADF_Statistic": None,
            "p_value": None,
            "is_stationary": None,
            "kpss_statistic": None,
            "kpss_p_value": None,
            "recommended_d": None,
            "recommended_lags": [],
            "exogenous_correlation": {},
        }

    series = pd.to_numeric(df_tab["Tasa_TAB"], errors="coerce").dropna()
    if len(series) <= 35:
        return {
            "error": f"Serie insuficiente para análisis EDA ({len(series)} observaciones; se requieren más de 35).",
            "ADF_Statistic": None,
            "p_value": None,
            "is_stationary": None,
            "kpss_statistic": None,
            "kpss_p_value": None,
            "recommended_d": None,
            "recommended_lags": [],
            "exogenous_correlation": {},
        }

    # 1. Tests de Estacionariedad (ADF + KPSS) y recomendación de diferenciación (recommended_d)
    if series.nunique() <= 1:
        report["ADF_Statistic"] = None
        report["p_value"] = None
        report["is_stationary"] = None
        report["kpss_statistic"] = None
        report["kpss_p_value"] = None
        report["recommended_d"] = 0
    else:
        p_val: Optional[float] = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_result = adfuller(series)
            adf_stat = _sanitize_float(adf_result[0])
            p_val = _sanitize_float(adf_result[1])
            report["ADF_Statistic"] = adf_stat
            report["p_value"] = p_val
            report["is_stationary"] = bool(p_val < 0.05) if p_val is not None else None
        except Exception:
            report["ADF_Statistic"] = None
            report["p_value"] = None
            report["is_stationary"] = None

        kpss_p_val: Optional[float] = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kpss_result = kpss(series, regression="c", nlags="auto")
            report["kpss_statistic"] = _sanitize_float(kpss_result[0])
            kpss_p_val = _sanitize_float(kpss_result[1])
            report["kpss_p_value"] = kpss_p_val
        except Exception:
            report["kpss_statistic"] = None
            report["kpss_p_value"] = None

        if p_val is None and kpss_p_val is None:
            report["recommended_d"] = None
        else:
            adf_stationary = p_val is not None and p_val < 0.05
            kpss_stationary = kpss_p_val is None or kpss_p_val >= 0.05
            report["recommended_d"] = 0 if (adf_stationary and kpss_stationary) else 1

    # 2. Funciones de autocorrelación ACF/PACF acotadas de forma segura al tamaño muestral
    max_lag = min(30, max(1, (len(series) // 2) - 1))
    strong_lags = []
    if series.nunique() > 1:
        try:
            _ = acf(series, nlags=max_lag)
            pacf_values = pacf(series, nlags=max_lag)
            for i in range(1, min(len(pacf_values), max_lag + 1)):
                score = _sanitize_float(pacf_values[i])
                if score is not None and abs(score) > 0.15:
                    strong_lags.append({"lag": i, "pacf_score": score})
        except Exception:
            strong_lags = []

    report["recommended_lags"] = strong_lags

    # 3. Correlación Cruzada con Exógenas (saneando NaN/Inf a None para JSON estricto)
    if df_exo is not None and not df_exo.empty:
        joined = df_tab[["Tasa_TAB"]].join(df_exo, how="inner").dropna()
        if len(joined) >= 2:
            raw_corr = joined.corr(numeric_only=True)["Tasa_TAB"].to_dict()
            raw_corr.pop("Tasa_TAB", None)
            report["exogenous_correlation"] = {
                str(col): _sanitize_float(val) for col, val in raw_corr.items()
            }
        else:
            report["exogenous_correlation"] = {
                str(col): None for col in df_exo.columns if col != "Tasa_TAB"
            }
    else:
        report["exogenous_correlation"] = {}

    return report


if __name__ == "__main__":
    from ingestion import get_tab_data

    df = get_tab_data()
    print("Test EDA Rápido:")
    print(run_eda(df.tail(1000)))

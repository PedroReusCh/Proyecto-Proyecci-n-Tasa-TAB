from typing import Optional

import holidays
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _generate_chilean_business_days(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Genera exactamente `horizon` días hábiles bancarios chilenos posteriores a `last_date`."""
    cl_holidays = holidays.country_holidays("CL")
    dates = []
    cur = pd.Timestamp(last_date).normalize() + pd.Timedelta(days=1)
    while len(dates) < horizon:
        if cur.weekday() < 5 and cur.date() not in cl_holidays:
            dates.append(cur)
        cur += pd.Timedelta(days=1)
    return pd.DatetimeIndex(dates)


def _extract_prophet_exog_importances(model: Prophet, exo_cols: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Extrae y normaliza los coeficientes de regresores exógenos en Prophet con respaldo seguro."""
    if not exo_cols:
        return {}, {}

    raw_coefs: dict[str, float] = {}
    try:
        from prophet.utilities import regressor_coefficients

        coef_df = regressor_coefficients(model)
        if coef_df is not None and not coef_df.empty:
            for _, row in coef_df.iterrows():
                reg = str(row["regressor"])
                val = float(row["coef"])
                if np.isfinite(val):
                    raw_coefs[reg] = val
    except Exception:
        pass

    vals = np.array([abs(raw_coefs.get(col, 0.0)) for col in exo_cols], dtype=float)
    vals = np.where(np.isfinite(vals), vals, 0.0)
    total = float(np.sum(vals))
    if total > 0.0:
        norm = vals / total
    else:
        norm = np.full(len(exo_cols), 1.0 / len(exo_cols), dtype=float)

    importances = {col: float(val) for col, val in zip(exo_cols, norm)}
    return importances, raw_coefs


def train_prophet(
    df_train: pd.DataFrame,
    df_test: Optional[pd.DataFrame] = None,
    target_col: str = "Tasa_TAB",
    horizon: Optional[int] = None,
) -> dict:
    """
    Entrena modelo Prophet de Meta alineado a días hábiles bancarios chilenos.
    Integra 'TPM' e 'IPC' de forma estrictamente causal si están presentes en df_train;
    si faltan, degrada limpiamente a modo univariado.
    """
    try:
        if df_train is None or len(df_train) == 0:
            raise ValueError("El DataFrame de entrenamiento está vacío.")
        if len(df_train) < 20:
            raise ValueError(
                f"Serie demasiado corta ({len(df_train)} filas; mínimo requerido: 20)."
            )
        if target_col not in df_train.columns:
            raise KeyError(f"Columna objetivo '{target_col}' no encontrada en df_train.")

        train_dates = pd.to_datetime(df_train.index)
        train_values = np.asarray(df_train[target_col], dtype=float)
        if not np.isfinite(train_values).all():
            raise ValueError("df_train contiene valores no finitos en la columna objetivo.")

        p_train = pd.DataFrame({"ds": train_dates, "y": train_values})

        exo_cols = []
        for col in ("TPM", "IPC"):
            if col in df_train.columns:
                col_vals = pd.to_numeric(df_train[col], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(col_vals).all():
                    p_train[col] = col_vals
                    exo_cols.append(col)

        if df_test is not None:
            if len(df_test) == 0:
                raise ValueError("El DataFrame de testeo está vacío.")
            if target_col not in df_test.columns:
                raise KeyError(f"Columna objetivo '{target_col}' no encontrada en df_test.")
            test_values = np.asarray(df_test[target_col], dtype=float)
            future_dates = pd.to_datetime(df_test.index)
        else:
            if horizon is None or int(horizon) <= 0:
                raise ValueError("Se requiere df_test o un horizon entero positivo.")
            test_values = None
            future_dates = _generate_chilean_business_days(train_dates.max(), int(horizon))

        # Serie exclusiva de días hábiles bancarios: desactivar estacionalidad semanal
        m = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=True)
        for col in exo_cols:
            if hasattr(m, "add_regressor"):
                m.add_regressor(col)

        m.fit(p_train)

        future = pd.DataFrame({"ds": future_dates})
        # Congelamiento causal en el origen T para cada regresor exógeno
        for col in exo_cols:
            future[col] = float(p_train[col].iloc[-1])

        forecast_full = m.predict(future)
        forecast = np.asarray(forecast_full["yhat"].values, dtype=float)

        feature_importances, raw_coefs = _extract_prophet_exog_importances(m, exo_cols)
        params_out = {
            "daily_seasonality": False,
            "weekly_seasonality": False,
            "yearly_seasonality": True,
            "regressors": exo_cols,
            "regressor_coefficients": raw_coefs,
        }

        if test_values is None:
            return {
                "model_name": "Prophet",
                "rmse": None,
                "mae": None,
                "forecast": forecast.tolist(),
                "params": params_out,
                "feature_importances": feature_importances,
            }

        rmse = float(np.sqrt(mean_squared_error(test_values, forecast)))
        mae = float(mean_absolute_error(test_values, forecast))

        return {
            "model_name": "Prophet",
            "rmse": rmse,
            "mae": mae,
            "forecast": forecast.tolist(),
            "params": params_out,
            "feature_importances": feature_importances,
        }
    except Exception as e:
        return {"model_name": "Prophet", "error": str(e)}

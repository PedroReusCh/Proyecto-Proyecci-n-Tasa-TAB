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


def train_prophet(
    df_train: pd.DataFrame,
    df_test: Optional[pd.DataFrame] = None,
    target_col: str = 'Tasa_TAB',
    horizon: Optional[int] = None,
) -> dict:
    """
    Entrena modelo Prophet de Meta alineado a días hábiles bancarios chilenos.
    Espera DataFrames con índice temporal. Si `df_test` es None, proyecta `horizon` días hábiles futuros.
    """
    try:
        if df_train is None or len(df_train) == 0:
            raise ValueError("El DataFrame de entrenamiento está vacío.")
        if target_col not in df_train.columns:
            raise KeyError(f"Columna objetivo '{target_col}' no encontrada en df_train.")

        train_dates = pd.to_datetime(df_train.index)
        train_values = np.asarray(df_train[target_col], dtype=float)
        if not np.isfinite(train_values).all():
            raise ValueError("df_train contiene valores no finitos en la columna objetivo.")

        p_train = pd.DataFrame({'ds': train_dates, 'y': train_values})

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
        m.fit(p_train)

        future = pd.DataFrame({'ds': future_dates})
        forecast_full = m.predict(future)
        forecast = np.asarray(forecast_full['yhat'].values, dtype=float)

        if test_values is None:
            return {
                'model_name': 'Prophet',
                'rmse': None,
                'mae': None,
                'forecast': forecast.tolist(),
            }

        rmse = float(np.sqrt(mean_squared_error(test_values, forecast)))
        mae = float(mean_absolute_error(test_values, forecast))

        return {
            'model_name': 'Prophet',
            'rmse': rmse,
            'mae': mae,
            'forecast': forecast.tolist(),
        }
    except Exception as e:
        return {'model_name': 'Prophet', 'error': str(e)}

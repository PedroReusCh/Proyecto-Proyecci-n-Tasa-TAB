from typing import Optional
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _prepare_statistical_inputs(
    train_series: pd.Series,
    test_series: Optional[pd.Series],
    horizon: Optional[int],
) -> tuple[pd.Series, Optional[np.ndarray], int]:
    """Valida series y normaliza el índice a pasos hábiles ordinales (RangeIndex)."""
    if train_series is None or len(train_series) == 0:
        raise ValueError("La serie de entrenamiento está vacía.")

    train_values = np.asarray(train_series, dtype=float)
    if not np.isfinite(train_values).all():
        raise ValueError("La serie de entrenamiento contiene valores no finitos (NaN o Inf).")

    if test_series is not None:
        steps = len(test_series)
        if steps <= 0:
            raise ValueError("La serie de testeo está vacía.")
        test_values = np.asarray(test_series, dtype=float)
        if not np.isfinite(test_values).all():
            raise ValueError("La serie de testeo contiene valores no finitos (NaN o Inf).")
    else:
        if horizon is None or int(horizon) <= 0:
            raise ValueError("Se requiere test_series o un horizon entero positivo.")
        steps = int(horizon)
        test_values = None

    clean_train = pd.Series(train_values, index=pd.RangeIndex(0, len(train_values)))
    return clean_train, test_values, steps


def _build_statistical_result(
    model_name: str,
    forecast: np.ndarray,
    test_values: Optional[np.ndarray],
) -> dict:
    """Construye la respuesta uniforme para backtesting o pronóstico futuro (test_series=None)."""
    forecast_arr = np.asarray(forecast, dtype=float)
    if test_values is None:
        return {
            'model_name': model_name,
            'rmse': None,
            'mae': None,
            'forecast': forecast_arr.tolist(),
        }

    rmse = float(np.sqrt(mean_squared_error(test_values, forecast_arr)))
    mae = float(mean_absolute_error(test_values, forecast_arr))
    return {
        'model_name': model_name,
        'rmse': rmse,
        'mae': mae,
        'forecast': forecast_arr.tolist(),
    }


def train_arima(
    train_series: pd.Series,
    test_series: Optional[pd.Series] = None,
    order=(5, 1, 0),
    horizon: Optional[int] = None,
) -> dict:
    """Entrena modelo ARIMA en pasos hábiles ordinales y retorna pronóstico."""
    try:
        clean_train, test_values, steps = _prepare_statistical_inputs(train_series, test_series, horizon)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(clean_train, order=order)
            fitted = model.fit()
            forecast = fitted.forecast(steps=steps)
        return _build_statistical_result('ARIMA', forecast, test_values)
    except Exception as e:
        return {'model_name': 'ARIMA', 'error': str(e)}


def train_holt_winters(
    train_series: pd.Series,
    test_series: Optional[pd.Series] = None,
    horizon: Optional[int] = None,
) -> dict:
    """Entrena suavizado exponencial de Holt-Winters en pasos hábiles ordinales."""
    try:
        clean_train, test_values, steps = _prepare_statistical_inputs(train_series, test_series, horizon)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Usamos aditivo asumiendo que la tasa fluctúa en torno a la tendencia sin varianza exponencial pura
            model = ExponentialSmoothing(
                clean_train,
                trend='add',
                seasonal=None,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(steps)
        return _build_statistical_result('Holt-Winters', forecast, test_values)
    except Exception as e:
        return {'model_name': 'Holt-Winters', 'error': str(e)}


def train_theta(
    train_series: pd.Series,
    test_series: Optional[pd.Series] = None,
    horizon: Optional[int] = None,
) -> dict:
    """Entrena modelo Theta Method sobre índice ordinal hábil sin relleno de fines de semana."""
    try:
        clean_train, test_values, steps = _prepare_statistical_inputs(train_series, test_series, horizon)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ThetaModel(clean_train, deseasonalize=False)
            fitted = model.fit()
            forecast = fitted.forecast(steps)
        return _build_statistical_result('Theta Method', forecast, test_values)
    except Exception as e:
        return {'model_name': 'Theta Method', 'error': str(e)}


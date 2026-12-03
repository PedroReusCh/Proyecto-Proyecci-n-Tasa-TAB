from typing import Optional, Union
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _extract_endog_and_exog(
    train_data: Union[pd.Series, pd.DataFrame],
    test_data: Optional[Union[pd.Series, pd.DataFrame]],
    exog_train: Optional[pd.DataFrame],
    target_col: str,
) -> tuple[pd.Series, Optional[pd.Series], Optional[pd.DataFrame]]:
    """Separa serie objetivo y columnas exógenas causales ('TPM', 'IPC') degradando limpiamente a univariado."""
    exo_df: Optional[pd.DataFrame] = None

    if isinstance(train_data, pd.DataFrame):
        if target_col not in train_data.columns:
            raise KeyError(f"Columna objetivo '{target_col}' no encontrada en train_series.")
        train_s = train_data[target_col]
        if exog_train is None:
            exo_cols = [c for c in ("TPM", "IPC") if c in train_data.columns]
            if exo_cols:
                candidate = train_data[exo_cols].apply(pd.to_numeric, errors="coerce")
                if np.isfinite(candidate.to_numpy(dtype=float)).all():
                    exo_df = candidate
    else:
        train_s = train_data

    if exog_train is not None and not exog_train.empty:
        exo_cols = [c for c in ("TPM", "IPC") if c in exog_train.columns] or list(exog_train.columns)
        candidate = exog_train[exo_cols].apply(pd.to_numeric, errors="coerce")
        if len(candidate) == len(train_s) and np.isfinite(candidate.to_numpy(dtype=float)).all():
            exo_df = candidate

    if isinstance(test_data, pd.DataFrame):
        if target_col not in test_data.columns:
            raise KeyError(f"Columna objetivo '{target_col}' no encontrada en test_series.")
        test_s: Optional[pd.Series] = test_data[target_col]
    else:
        test_s = test_data

    return train_s, test_s, exo_df


def _extract_convergence_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Extrae y deduplica advertencias de convergencia capturadas durante el ajuste."""
    messages: list[str] = []
    seen: set[str] = set()
    for w in caught:
        cat_name = getattr(w.category, "__name__", str(w.category))
        msg_text = str(w.message).strip()
        if "ConvergenceWarning" in cat_name or "converg" in msg_text.lower():
            formatted = f"{cat_name}: {msg_text}"
            if formatted not in seen:
                seen.add(formatted)
                messages.append(formatted)
                if len(messages) >= 5:
                    break
    return messages


def _prepare_statistical_inputs(
    train_series: pd.Series,
    test_series: Optional[pd.Series],
    horizon: Optional[int],
) -> tuple[pd.Series, Optional[np.ndarray], int]:
    """Valida series (longitud mínima 20) y normaliza el índice a pasos hábiles ordinales (RangeIndex)."""
    if train_series is None or len(train_series) == 0:
        raise ValueError("La serie de entrenamiento está vacía.")

    train_values = np.asarray(train_series, dtype=float)
    if not np.isfinite(train_values).all():
        raise ValueError("La serie de entrenamiento contiene valores no finitos (NaN o Inf).")
    if len(train_values) < 20:
        raise ValueError(
            f"Serie demasiado corta ({len(train_values)} filas; mínimo requerido: 20)."
        )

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


def _normalize_exog_importances(exo_cols: list[str], fitted_params: dict) -> dict[str, float]:
    """Normaliza las magnitudes de coeficientes exógenos de SARIMAX/ARIMA."""
    if not exo_cols:
        return {}
    raw = np.array([abs(float(fitted_params.get(c, 0.0))) for c in exo_cols], dtype=float)
    raw = np.where(np.isfinite(raw), raw, 0.0)
    total = float(np.sum(raw))
    if total > 0.0:
        norm = raw / total
    else:
        norm = np.full(len(exo_cols), 1.0 / len(exo_cols), dtype=float)
    return {col: float(val) for col, val in zip(exo_cols, norm)}


def _build_statistical_result(
    model_name: str,
    forecast: np.ndarray,
    test_values: Optional[np.ndarray],
    params: Optional[dict] = None,
    feature_importances: Optional[dict] = None,
    warnings_list: Optional[list[str]] = None,
) -> dict:
    """Construye la respuesta uniforme para backtesting o pronóstico futuro (test_series=None)."""
    forecast_arr = np.asarray(forecast, dtype=float)
    result = {
        "model_name": model_name,
        "rmse": None,
        "mae": None,
        "forecast": forecast_arr.tolist(),
        "params": params or {},
        "feature_importances": feature_importances or {},
        "warnings": list(warnings_list or []),
    }
    if test_values is None:
        return result

    result["rmse"] = float(np.sqrt(mean_squared_error(test_values, forecast_arr)))
    result["mae"] = float(mean_absolute_error(test_values, forecast_arr))
    return result


def train_arima(
    train_series: Union[pd.Series, pd.DataFrame],
    test_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    order=(5, 1, 0),
    horizon: Optional[int] = None,
    exog_train: Optional[pd.DataFrame] = None,
    exog_test: Optional[pd.DataFrame] = None,
    target_col: str = "Tasa_TAB",
    timeout: Optional[float] = None,
) -> dict:
    """
    Entrena modelo ARIMA / SARIMAX en pasos hábiles ordinales.
    Si 'TPM'/'IPC' están disponibles en train_series o exog_train, los integra de forma
    estrictamente causal (congelando el último valor conocido para futuro/test);
    si faltan, degrada limpiamente a modo univariado.
    """
    try:
        train_s, test_s, exo_df = _extract_endog_and_exog(
            train_series, test_series, exog_train, target_col
        )
        clean_train, test_values, steps = _prepare_statistical_inputs(train_s, test_s, horizon)

        exo_cols = list(exo_df.columns) if exo_df is not None else []
        exog_fit = None
        exog_future = None
        if exo_df is not None and len(exo_cols) > 0:
            exog_fit = pd.DataFrame(
                exo_df.to_numpy(dtype=float),
                columns=exo_cols,
                index=clean_train.index,
            )
            # Congelamiento causal en el origen T (nunca leer exog_test / test_series)
            last_exo = exog_fit.iloc[-1].to_numpy(dtype=float)
            future_index = pd.RangeIndex(len(clean_train), len(clean_train) + steps)
            exog_future = pd.DataFrame(
                np.tile(last_exo, (steps, 1)),
                columns=exo_cols,
                index=future_index,
            )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            model = ARIMA(clean_train, exog=exog_fit, order=order)
            fitted = model.fit()
            forecast = fitted.forecast(steps=steps, exog=exog_future)
        conv_warnings = _extract_convergence_warnings(caught_warnings)

        fitted_params_dict = {
            str(k): float(v)
            for k, v in fitted.params.to_dict().items()
            if np.isfinite(float(v))
        }
        params_out = {
            "order": list(order),
            "exog_cols": exo_cols,
            "mode": "SARIMAX" if exo_cols else "ARIMA",
            "aic": float(fitted.aic) if np.isfinite(float(fitted.aic)) else None,
            "coefficients": fitted_params_dict,
        }
        fi = _normalize_exog_importances(exo_cols, fitted_params_dict)
        return _build_statistical_result(
            "ARIMA",
            forecast,
            test_values,
            params=params_out,
            feature_importances=fi,
            warnings_list=conv_warnings,
        )
    except Exception as e:
        return {"model_name": "ARIMA", "error": str(e)}


def train_holt_winters(
    train_series: Union[pd.Series, pd.DataFrame],
    test_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    horizon: Optional[int] = None,
    target_col: str = "Tasa_TAB",
    timeout: Optional[float] = None,
) -> dict:
    """Entrena suavizado exponencial de Holt-Winters en pasos hábiles ordinales."""
    try:
        train_s, test_s, _ = _extract_endog_and_exog(train_series, test_series, None, target_col)
        clean_train, test_values, steps = _prepare_statistical_inputs(train_s, test_s, horizon)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            model = ExponentialSmoothing(
                clean_train,
                trend="add",
                seasonal=None,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(steps)
        conv_warnings = _extract_convergence_warnings(caught_warnings)

        params_out = {
            "trend": "add",
            "seasonal": None,
            "smoothing_level": float(fitted.params.get("smoothing_level", 0.0)),
            "smoothing_trend": float(fitted.params.get("smoothing_trend", 0.0)),
        }
        return _build_statistical_result(
            "Holt-Winters",
            forecast,
            test_values,
            params=params_out,
            feature_importances={},
            warnings_list=conv_warnings,
        )
    except Exception as e:
        return {"model_name": "Holt-Winters", "error": str(e)}


def train_theta(
    train_series: Union[pd.Series, pd.DataFrame],
    test_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    horizon: Optional[int] = None,
    target_col: str = "Tasa_TAB",
    timeout: Optional[float] = None,
) -> dict:
    """Entrena modelo Theta Method sobre índice ordinal hábil sin relleno de fines de semana."""
    try:
        train_s, test_s, _ = _extract_endog_and_exog(train_series, test_series, None, target_col)
        clean_train, test_values, steps = _prepare_statistical_inputs(train_s, test_s, horizon)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            model = ThetaModel(clean_train, deseasonalize=False)
            fitted = model.fit()
            forecast = fitted.forecast(steps)
        conv_warnings = _extract_convergence_warnings(caught_warnings)

        raw_params = getattr(fitted, "params", {})
        if hasattr(raw_params, "to_dict"):
            raw_params = raw_params.to_dict()
        params_out = {
            "deseasonalize": False,
            **{
                str(k): float(v)
                for k, v in dict(raw_params).items()
                if np.isfinite(float(v))
            },
        }
        return _build_statistical_result(
            "Theta Method",
            forecast,
            test_values,
            params=params_out,
            feature_importances={},
            warnings_list=conv_warnings,
        )
    except Exception as e:
        return {"model_name": "Theta Method", "error": str(e)}


def train_naive_persistence(
    train_series: Union[pd.Series, pd.DataFrame],
    test_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    horizon: Optional[int] = None,
    target_col: str = "Tasa_TAB",
    timeout: Optional[float] = None,
) -> dict:
    """
    Entrena modelo base de referencia Naive de Persistencia (último valor observado y_T)
    en pasos hábiles ordinales. Soporta evaluación backtest o modo futuro (test_series=None).
    """
    try:
        train_s, test_s, _ = _extract_endog_and_exog(train_series, test_series, None, target_col)
        clean_train, test_values, steps = _prepare_statistical_inputs(train_s, test_s, horizon)
        last_value = float(clean_train.iloc[-1])
        forecast = np.full(steps, last_value, dtype=float)
        params_out = {
            "strategy": "last_value_persistence",
            "last_value": last_value,
        }
        return _build_statistical_result(
            "Naive (Benchmark)", forecast, test_values, params=params_out, feature_importances={}
        )
    except Exception as e:
        return {"model_name": "Naive (Benchmark)", "error": str(e)}

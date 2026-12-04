import contextvars
import importlib
import inspect
import json
import logging
import math
import os
import threading
from datetime import datetime
from typing import Optional

import holidays
import numpy as np
import pandas as pd

from backend.config import get_settings
from backend.utils.file_io import atomic_write_json, backup_corrupt_file
from backend.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)

# Placeholders para lazy-import compatible con monkeypatch en pruebas
train_arima = None
train_holt_winters = None
train_theta = None
train_naive_persistence = None
train_prophet = None
train_xgboost = None
train_lightgbm = None
train_catboost = None
train_elasticnet = None
train_nbeats = None
train_lstm_keras = None
train_lstm_torch = None

_DEFAULT_LOG_FILE_PATH = str(get_settings().history_file_path)
LOG_FILE_PATH = _DEFAULT_LOG_FILE_PATH
MAX_HISTORY_ENTRIES = 200
_history_lock = threading.RLock()

# Mapa canónico de nombres alineado 1:1 con MODEL_COLORS en frontend/src/constants/models.js
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "train_arima": "ARIMA",
    "train_prophet": "Prophet",
    "train_holt_winters": "Holt-Winters",
    "train_theta": "Theta Method",
    "train_xgboost": "XGBoost (Optuna)",
    "train_lightgbm": "LightGBM (Optuna)",
    "train_catboost": "CatBoost (Optuna)",
    "train_elasticnet": "ElasticNet (Optuna)",
    "train_nbeats": "N-BEATS (NeuralForecast)",
    "train_lstm_keras": "LSTM (Keras)",
    "train_lstm_torch": "LSTM (PyTorch)",
    "train_naive_persistence": "Naive (Benchmark)",
}


def _resolve_log_file_path() -> str:
    if LOG_FILE_PATH != _DEFAULT_LOG_FILE_PATH:
        return LOG_FILE_PATH
    return str(get_settings().history_file_path)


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


def _load_model_specs(
    has_exog_cols: bool,
    include_models: Optional[set[str]] = None,
) -> list[dict]:
    """Carga perezosamente los módulos de modelos evitando importar librerías no seleccionadas."""
    registry = [
        ("train_arima", "backend.models.statistical_models", "df" if has_exog_cols else "series"),
        ("train_prophet", "backend.models.prophet_model", "df"),
        ("train_holt_winters", "backend.models.statistical_models", "series"),
        ("train_theta", "backend.models.statistical_models", "series"),
        ("train_xgboost", "backend.models.boost_models", "df"),
        ("train_lightgbm", "backend.models.boost_models", "df"),
        ("train_catboost", "backend.models.boost_models", "df"),
        ("train_elasticnet", "backend.models.boost_models", "df"),
        ("train_nbeats", "backend.models.advanced_dl", "df"),
        ("train_lstm_keras", "backend.models.lstm_keras", "df"),
        ("train_lstm_torch", "backend.models.lstm_torch", "df"),
        ("train_naive_persistence", "backend.models.statistical_models", "series"),
    ]
    allowed: Optional[set[str]] = None
    if include_models is not None:
        allowed = {str(m).strip() for m in include_models if str(m).strip()}

    specs = []
    for attr_name, module_path, input_type in registry:
        canonical_name = MODEL_DISPLAY_NAMES.get(attr_name, attr_name)
        if allowed is not None and canonical_name not in allowed and attr_name not in allowed:
            continue

        func = globals().get(attr_name)
        if func is None:
            try:
                module = importlib.import_module(module_path)
                func = getattr(module, attr_name)
            except Exception as exc:
                err_msg = f"Dependencia opcional no disponible ({module_path}): {exc}"

                def _unavailable_model(*_args, _err=err_msg, _name=canonical_name, **_kwargs):
                    return {"model_name": _name, "error": _err}

                _unavailable_model.__name__ = attr_name
                func = _unavailable_model
        specs.append({"func": func, "input_type": input_type})

    if not specs:
        raise ValueError(
            "Ningún modelo en competencia coincide con el filtro solicitado; no es posible seleccionar un ganador."
        )
    return specs


def get_tournament_history():
    """Retorna el historial completo de torneos desde el archivo JSON persistente de forma thread-safe."""
    target_path = _resolve_log_file_path()
    with _history_lock:
        if os.path.exists(target_path):
            try:
                with open(target_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                backup_corrupt_file(target_path)
                return []
            except Exception:
                return []
        return []


def log_tournament_results(
    winner_name: str,
    winner_metrics: dict,
    params: dict,
    scoreboard: list,
    feature_importances: dict = None,
    winner_xai: dict = None,
):
    """Guarda un registro JSON persistente y atómico de los hiperparámetros, XAI y métricas del torneo."""
    fi = dict(feature_importances) if feature_importances else {}
    xai_payload = (
        dict(winner_xai)
        if winner_xai is not None
        else {"params": dict(params or {}), "feature_importances": fi}
    )
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "model_name": winner_name,
        "metrics": winner_metrics,
        "params": params,
        "feature_importances": fi,
        "winner_xai": xai_payload,
        "scoreboard": scoreboard,
    }

    target_path = _resolve_log_file_path()
    max_entries = max(1, int(get_settings().max_history_entries))
    with _history_lock:
        history = get_tournament_history()
        history.append(log_entry)
        if len(history) > max_entries:
            history = history[-max_entries:]

        try:
            atomic_write_json(target_path, history, indent=4, ensure_ascii=False)
        except Exception as e:
            logger.error("Error escribiendo el log del torneo: %s", e)


def _resolve_model_display_name(model_func) -> str:
    """Resuelve el nombre canónico del modelo a partir de MODEL_DISPLAY_NAMES."""
    func_name = getattr(model_func, "__name__", "")
    if func_name in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[func_name]
    for canonical_fn, display_name in MODEL_DISPLAY_NAMES.items():
        if canonical_fn in func_name:
            return display_name
    cleaned = func_name.replace("train_", "").replace("_model", "").strip("_")
    return cleaned or "Modelo Desconocido"


def _compute_financial_metrics(
    y_train: np.ndarray,
    y_test: np.ndarray,
    forecast: np.ndarray,
    mae_override: float,
) -> dict[str, float]:
    """
    Calcula métricas financieras integrales fuera de muestra:
    MASE (con guarda si mae_naive_in_sample == 0), sMAPE (%),
    Directional Accuracy (incluyendo 0.0 == 0.0) y Bias medio.
    """
    if len(y_train) >= 2:
        mae_naive_in_sample = float(np.mean(np.abs(np.diff(y_train))))
    else:
        mae_naive_in_sample = 0.0

    if not np.isfinite(mae_naive_in_sample) or mae_naive_in_sample <= 1e-12:
        mase = 0.0 if mae_override <= 1e-12 else float(mae_override / 1e-8)
    else:
        mase = float(mae_override / mae_naive_in_sample)

    denom = np.abs(y_test) + np.abs(forecast)
    smape_terms = np.where(denom > 1e-12, (2.0 * np.abs(y_test - forecast)) / denom, 0.0)
    smape = float(100.0 * np.mean(smape_terms))

    y_last = float(y_train[-1])
    prev_true = np.concatenate(([y_last], y_test[:-1]))
    prev_pred = np.concatenate(([y_last], forecast[:-1]))
    delta_true = y_test - prev_true
    delta_pred = forecast - prev_pred
    delta_true = np.where(np.abs(delta_true) <= 1e-12, 0.0, delta_true)
    delta_pred = np.where(np.abs(delta_pred) <= 1e-12, 0.0, delta_pred)
    directional_accuracy = float(np.mean(np.sign(delta_pred) == np.sign(delta_true)))

    bias = float(np.mean(forecast - y_test))
    return {
        "mase": mase,
        "smape": smape,
        "directional_accuracy": directional_accuracy,
        "bias": bias,
    }


def _func_accepts_kwarg(func, kwarg_name: str) -> bool:
    """Verifica si una función (o mock) acepta un parámetro por nombre o **kwargs."""
    try:
        params = inspect.signature(func).parameters
        if kwarg_name in params:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def _compute_step_conformal_quantiles(
    residual_matrix: np.ndarray,
    horizon: int,
    alpha: float = 0.05,
    mae_fallback: float = 0.0,
) -> np.ndarray:
    """
    Calcula cuantiles conformales por paso s agrupando residuales normalizados por escala
    local de horizonte de pasos vecinos hasta reunir n_s >= 30 (idealmente >= 40 cuando
    hay >= 40 residuales disponibles para evitar colapso al máximo muestral 1.0).
    Si n_s < 10 en pliegue único, respalda con escala empírica sqrt(pi/2) * MAE.
    """
    n_folds, h = residual_matrix.shape
    total_available = n_folds * h
    target_pool = min(40, total_available) if total_available >= 40 else min(30, total_available)

    # Estimar escala suave por paso s para combinar pasos vecinos con heterocedasticidad de horizonte
    raw_step_mae = np.nanmean(residual_matrix, axis=0)
    raw_step_mae = np.where(np.isfinite(raw_step_mae), raw_step_mae, float(mae_fallback))
    global_mae = max(float(np.mean(raw_step_mae)), float(mae_fallback), 1e-8)

    if h >= 3:
        radius = max(1, min(4, h // 6))
        step_scale = np.zeros(h, dtype=float)
        for j in range(h):
            lo_j = max(0, j - radius)
            hi_j = min(h, j + radius + 1)
            step_scale[j] = max(float(np.mean(raw_step_mae[lo_j:hi_j])), global_mae * 0.25, 1e-8)
    else:
        step_scale = np.maximum(raw_step_mae, 1e-8)

    norm_residuals = residual_matrix / step_scale[np.newaxis, :]

    quantiles = np.zeros(horizon, dtype=float)
    for s in range(horizon):
        s_ref = min(s, h - 1)
        step_order = sorted(range(h), key=lambda j: (abs(j - s_ref), j))
        pool: list[float] = []
        for j in step_order:
            pool.extend(norm_residuals[:, j].tolist())
            if len(pool) >= target_pool:
                break

        arr = np.asarray(pool, dtype=float)
        arr = arr[np.isfinite(arr)]
        n_s = len(arr)
        if n_s == 0:
            quantiles[s] = max(0.0, 1.96 * math.sqrt(math.pi / 2.0) * float(mae_fallback))
            continue

        q_level = min(1.0, math.ceil((n_s + 1) * (1.0 - alpha)) / n_s)
        q_norm = float(np.quantile(arr, q_level, method="higher"))
        q_s = float(step_scale[s_ref] * q_norm)

        if n_s < 10:
            raw_pool = residual_matrix[:, s_ref]
            raw_mae = float(np.mean(raw_pool[np.isfinite(raw_pool)])) if np.any(np.isfinite(raw_pool)) else float(mae_fallback)
            empirical_scale = 1.96 * math.sqrt(math.pi / 2.0) * max(raw_mae, float(mae_fallback))
            q_s = max(q_s, empirical_scale)

        quantiles[s] = max(0.0, q_s)

    return quantiles


def _evaluate_conformal_intervals(
    df_engineered: pd.DataFrame,
    splits: list[int],
    folds_map: dict[int, dict],
    horizon: int,
    winner_mae: float,
    alpha: float = 0.05,
) -> tuple[np.ndarray, float, float]:
    """
    Evalúa PICP_95 y Winkler Score en esquema leave-one-fold-out (cross-conformal) cuando
    hay >= 2 pliegues, y calcula los cuantiles finales sobre todos los pliegues CV.
    """
    fold_indices = sorted(folds_map.keys())
    actual_rows = []
    pred_rows = []
    res_rows = []

    for k in fold_indices:
        split_k = splits[k]
        actual_k = df_engineered["Tasa_TAB"].iloc[split_k : split_k + horizon].to_numpy(dtype=float)
        pred_k = np.asarray(folds_map[k]["forecast"], dtype=float)
        actual_rows.append(actual_k)
        pred_rows.append(pred_k)
        res_rows.append(np.abs(actual_k - pred_k))

    actual_mat = np.vstack(actual_rows)
    pred_mat = np.vstack(pred_rows)
    res_mat = np.vstack(res_rows)

    q_final = _compute_step_conformal_quantiles(res_mat, horizon=horizon, alpha=alpha, mae_fallback=winner_mae)

    covered_flags: list[bool] = []
    winkler_scores: list[float] = []
    n_folds = len(fold_indices)

    for idx in range(n_folds):
        if n_folds >= 2:
            calib_mat = np.delete(res_mat, idx, axis=0)
            q_eval = _compute_step_conformal_quantiles(
                calib_mat, horizon=horizon, alpha=alpha, mae_fallback=winner_mae
            )
        else:
            q_eval = q_final

        lower_k = np.maximum(0.0, pred_mat[idx] - q_eval)
        upper_k = pred_mat[idx] + q_eval
        y_k = actual_mat[idx]

        for i in range(horizon):
            lo = float(lower_k[i])
            hi = float(upper_k[i])
            yi = float(y_k[i])
            width = hi - lo
            covered_flags.append(lo <= yi <= hi)
            if yi < lo:
                winkler_scores.append(width + (2.0 / alpha) * (lo - yi))
            elif yi > hi:
                winkler_scores.append(width + (2.0 / alpha) * (yi - hi))
            else:
                winkler_scores.append(width)

    picp_95 = float(np.mean(covered_flags)) if covered_flags else 0.0
    winkler_score = float(np.mean(winkler_scores)) if winkler_scores else 0.0
    return q_final, picp_95, winkler_score


def _determine_dl_seed_flags(include_models: Optional[set[str]] = None) -> tuple[bool, bool]:
    """Determina si el subconjunto de modelos requiere inicializar semillas de TensorFlow o PyTorch."""
    if include_models is None:
        return True, True
    allowed = {str(m).strip() for m in include_models if str(m).strip()}
    needs_tf = bool({"LSTM (Keras)", "train_lstm_keras"} & allowed)
    needs_torch = bool(
        {"LSTM (PyTorch)", "train_lstm_torch", "N-BEATS (NeuralForecast)", "train_nbeats"} & allowed
    )
    return needs_tf, needs_torch


def run_automl_tournament(
    df_engineered: pd.DataFrame,
    horizon: int = 30,
    timeout: int = 300,
    log_callback=None,
    seed: int = 42,
    include_models: Optional[set[str]] = None,
    max_workers: Optional[int] = None,
) -> dict:
    """
    Ejecuta validación cruzada temporal Expanding-Window Walk-Forward CV sobre los 11 modelos,
    selecciona al ganador por MAE promedio CV con desempate determinista, calibra intervalos
    Split Conformal al 95%, expone XAI (winner_xai) y reentrena al 100% para pronóstico futuro.
    """
    import concurrent.futures

    needs_tf, needs_torch = _determine_dl_seed_flags(include_models)
    set_global_seed(seed, seed_tensorflow=needs_tf, seed_torch=needs_torch)

    n_total = len(df_engineered)
    h = int(horizon)
    min_operational_rows = h + 20
    if h <= 0 or n_total < min_operational_rows:
        raise ValueError(
            f"Serie insuficiente ({n_total} filas) para evaluar el horizonte solicitado ({h}); mínimo operativo: {min_operational_rows} filas."
        )

    # Regla de pliegues Expanding-Window Walk-Forward CV con reducción adaptativa
    if h <= 30:
        k_base = 5
    elif h <= 180:
        k_base = 3
    else:
        k_base = 2

    min_train = max(30, min(60, n_total - h))
    k_eff = min(k_base, max(1, (n_total - min_train) // h))
    splits = [n_total - (k_eff - k) * h for k in range(k_eff)]

    _log_lock = threading.Lock()

    def _safe_log(msg: str) -> None:
        if log_callback:
            with _log_lock:
                log_callback(msg)

    _safe_log(
        f"📐 [Walk-Forward CV] Configurados {k_eff} pliegue(s) expansivo(s) para horizonte h={h} (N={n_total})."
    )

    def run_safe(model_func, *args, **kwargs):
        name = _resolve_model_display_name(model_func)
        _safe_log(f"🧠 [Modelo] Iniciando entrenamiento de {name}...")
        try:
            res = model_func(*args, **kwargs)
            res["model_name"] = name
            for w_msg in res.get("warnings") or []:
                _safe_log(f"⚠️ [Convergencia] {name}: {w_msg}")
            if "error" in res:
                _safe_log(f"❌ [Modelo] {name} finalizó con error: {res['error']}")
            else:
                _safe_log(
                    f"✅ [Modelo] {name} entrenado con éxito (MAE: {res['mae']:.4f} | RMSE: {res['rmse']:.4f})"
                )
            return res
        except Exception as e:
            _safe_log(f"❌ [Modelo] Error imprevisto en {name}: {str(e)}")
            return {"model_name": name, "error": str(e)}

    has_exog_cols = any(c in df_engineered.columns for c in ("TPM", "IPC"))
    model_specs = _load_model_specs(has_exog_cols, include_models=include_models)
    effective_workers = (
        max(1, min(int(max_workers), len(model_specs)))
        if max_workers is not None
        else max(1, len(model_specs))
    )

    # Diccionario por nombre normalizado -> mapa fold_idx -> resultado
    fold_results_by_model: dict[str, dict[int, dict]] = {}
    spec_by_name: dict[str, dict] = {}
    if timeout is not None:
        margin = min(30.0, max(0.25, float(timeout) * 0.25))
        fold_wait_timeout = float(timeout) + margin
    else:
        fold_wait_timeout = None

    for fold_idx, split_k in enumerate(splits):
        df_train_k = df_engineered.iloc[:split_k]
        df_test_k = df_engineered.iloc[split_k : split_k + h]
        series_train_k = df_train_k["Tasa_TAB"]
        series_test_k = df_test_k["Tasa_TAB"]

        _safe_log(
            f"🔁 [Walk-Forward CV] Pliegue {fold_idx + 1}/{k_eff}: train={len(df_train_k)} filas, test={len(df_test_k)} filas."
        )

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers)
        timed_out = False
        try:
            future_to_name = {}
            for spec in model_specs:
                func = spec["func"]
                display_name = _resolve_model_display_name(func)
                spec_by_name[display_name] = spec
                args = (series_train_k, series_test_k) if spec["input_type"] == "series" else (df_train_k, df_test_k)
                kwargs = {}
                if timeout is not None and _func_accepts_kwarg(func, "timeout"):
                    kwargs["timeout"] = timeout
                if _func_accepts_kwarg(func, "seed"):
                    kwargs["seed"] = seed
                ctx = contextvars.copy_context()
                fut = executor.submit(ctx.run, run_safe, func, *args, **kwargs)
                future_to_name[fut] = display_name

            try:
                for fut in concurrent.futures.as_completed(future_to_name, timeout=fold_wait_timeout):
                    try:
                        res = fut.result()
                    except Exception as exc:
                        _safe_log(f"❌ [Modelo] Excepción en futuro de {future_to_name[fut]}: {exc}")
                        continue

                    if (
                        isinstance(res, dict)
                        and "error" not in res
                        and res.get("mae") is not None
                        and res.get("rmse") is not None
                        and np.isfinite(res["mae"])
                        and np.isfinite(res["rmse"])
                        and isinstance(res.get("forecast"), list)
                        and len(res["forecast"]) == len(df_test_k)
                    ):
                        m_name = res["model_name"]
                        y_train_arr = series_train_k.to_numpy(dtype=float)
                        y_test_arr = series_test_k.to_numpy(dtype=float)
                        forecast_arr = np.asarray(res["forecast"], dtype=float)
                        if np.all(np.isfinite(forecast_arr)):
                            fin_metrics = _compute_financial_metrics(
                                y_train_arr, y_test_arr, forecast_arr, float(res["mae"])
                            )
                            res = dict(res)
                            res.update(fin_metrics)
                            fold_results_by_model.setdefault(m_name, {})[fold_idx] = res
            except concurrent.futures.TimeoutError:
                timed_out = True
                pending_names = [name for fut, name in future_to_name.items() if not fut.done()]
                for fut in future_to_name:
                    if not fut.done():
                        fut.cancel()
                _safe_log(
                    f"⚠️ [Walk-Forward CV] Timeout global ({fold_wait_timeout:.1f}s) alcanzado en pliegue {fold_idx + 1}/{k_eff}. Modelos omitidos: {', '.join(pending_names)}."
                )
        finally:
            if timed_out:
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True)

    last_fold_idx = k_eff - 1
    aggregated_results = []
    for m_name, folds_map in fold_results_by_model.items():
        if last_fold_idx not in folds_map:
            continue
        valid_folds = [folds_map[idx] for idx in sorted(folds_map)]
        avg_mae = float(np.mean([r["mae"] for r in valid_folds]))
        avg_rmse = float(np.mean([r["rmse"] for r in valid_folds]))
        avg_mase = float(np.mean([r["mase"] for r in valid_folds]))
        avg_smape = float(np.mean([r["smape"] for r in valid_folds]))
        avg_da = float(np.mean([r["directional_accuracy"] for r in valid_folds]))
        avg_bias = float(np.mean([r["bias"] for r in valid_folds]))
        last_res = folds_map[last_fold_idx]
        aggregated_results.append(
            {
                "model_name": m_name,
                "mae": avg_mae,
                "rmse": avg_rmse,
                "mase": avg_mase,
                "smape": avg_smape,
                "directional_accuracy": avg_da,
                "bias": avg_bias,
                "params": dict(last_res.get("params") or {}),
                "feature_importances": dict(last_res.get("feature_importances") or {}),
                "last_forecast": [float(v) for v in last_res["forecast"]],
                "spec": spec_by_name[m_name],
            }
        )

    if not aggregated_results:
        raise ValueError("Todos los modelos en competencia arrojaron error. No es posible seleccionar un ganador.")

    # Ordenar por MAE promedio CV (menor es mejor) con desempate determinista compuesto
    aggregated_results = sorted(
        aggregated_results,
        key=lambda x: (round(x["mae"], 8), round(x["rmse"], 8), x["model_name"]),
    )

    winner_entry = aggregated_results[0]
    winner_name = winner_entry["model_name"]
    winner_params = dict(winner_entry["params"])
    winner_fi = dict(winner_entry["feature_importances"])

    # Calibración Split Conformal al 95% sobre residuales CV del modelo ganador
    q_conformal, picp_95, winkler_score = _evaluate_conformal_intervals(
        df_engineered=df_engineered,
        splits=splits,
        folds_map=fold_results_by_model[winner_name],
        horizon=h,
        winner_mae=winner_entry["mae"],
        alpha=0.05,
    )

    winner_metrics = {
        "rmse": winner_entry["rmse"],
        "mae": winner_entry["mae"],
        "mase": winner_entry["mase"],
        "smape": winner_entry["smape"],
        "directional_accuracy": winner_entry["directional_accuracy"],
        "bias": winner_entry["bias"],
        "picp_95": picp_95,
        "winkler_score": winkler_score,
    }
    winner_xai = {
        "params": winner_params,
        "feature_importances": winner_fi,
    }

    scoreboard = [
        {
            "model": r["model_name"],
            "mae": r["mae"],
            "rmse": r["rmse"],
            "mase": r["mase"],
            "smape": r["smape"],
            "directional_accuracy": r["directional_accuracy"],
            "bias": r["bias"],
        }
        for r in aggregated_results
    ]

    # Registrar ejecución en el historial persistente
    log_tournament_results(
        winner_name,
        winner_metrics,
        winner_params,
        scoreboard,
        feature_importances=winner_fi,
        winner_xai=winner_xai,
    )

    # Reentrenar ganador sobre el 100% de la serie con fallback ordenado al siguiente del scoreboard
    future_forecast = None
    for candidate in aggregated_results:
        spec = candidate["spec"]
        func = spec["func"]
        c_name = candidate["model_name"]
        _safe_log(
            f"🚀 [Futuro] Reentrenando {c_name} sobre el 100% de la serie ({n_total} filas) para horizonte h={h}..."
        )
        try:
            fut_kwargs = {}
            if timeout is not None and _func_accepts_kwarg(func, "timeout"):
                fut_kwargs["timeout"] = timeout
            if _func_accepts_kwarg(func, "seed"):
                fut_kwargs["seed"] = seed

            def _invoke_full():
                if spec["input_type"] == "series":
                    return func(df_engineered["Tasa_TAB"], test_series=None, horizon=h, **fut_kwargs)
                fut_kwargs["df_test"] = None
                fut_kwargs["horizon"] = h
                return func(df_engineered, **fut_kwargs)

            fut_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            fut_timed_out = False
            try:
                fut_call = fut_exec.submit(_invoke_full)
                res_fut = fut_call.result(timeout=fold_wait_timeout)
            except concurrent.futures.TimeoutError:
                fut_timed_out = True
                fut_call.cancel()
                _safe_log(f"⚠️ [Futuro] Timeout ({fold_wait_timeout:.1f}s) al reentrenar {c_name} al 100%. Intentando siguiente modelo...")
                continue
            finally:
                if fut_timed_out:
                    fut_exec.shutdown(wait=False, cancel_futures=True)
                else:
                    fut_exec.shutdown(wait=True)

            if (
                isinstance(res_fut, dict)
                and "error" not in res_fut
                and isinstance(res_fut.get("forecast"), list)
                and len(res_fut["forecast"]) == h
                and np.all(np.isfinite(res_fut["forecast"]))
            ):
                for w_msg in res_fut.get("warnings") or []:
                    _safe_log(f"⚠️ [Convergencia] {c_name} (futuro): {w_msg}")
                future_forecast = [float(v) for v in res_fut["forecast"]]
                _safe_log(f"✅ [Futuro] Pronóstico futuro generado con {c_name} ({h} días hábiles).")
                break

            err_msg = (
                res_fut.get("error", "pronóstico inválido o longitud incompatible")
                if isinstance(res_fut, dict)
                else "respuesta inválida"
            )
            _safe_log(f"⚠️ [Futuro] {c_name} falló en reentrenamiento 100% ({err_msg}). Intentando siguiente modelo...")
        except Exception as exc:
            _safe_log(f"⚠️ [Futuro] Excepción al reentrenar {c_name} al 100%: {exc}. Intentando siguiente modelo...")

    if future_forecast is None:
        raise ValueError("Todos los modelos del scoreboard fallaron al generar el pronóstico futuro.")

    # Generar data de ploteo expandida (último año real) alineada al último pliegue
    tail_len = min(n_total, 365)
    df_plot = df_engineered.iloc[-tail_len:]
    dates_plot = df_plot.index.strftime("%Y-%m-%d").tolist()
    actuals_plot = df_plot["Tasa_TAB"].tolist()

    padding = [None] * max(0, len(df_plot) - h)
    winner_forecast = winner_entry["last_forecast"]
    forecast_plot = padding + winner_forecast

    confidence_upper = [float(val + q_conformal[t]) for t, val in enumerate(winner_forecast)]
    confidence_lower = [float(max(0.0, val - q_conformal[t])) for t, val in enumerate(winner_forecast)]

    all_forecasts = {
        r["model_name"]: padding + r["last_forecast"]
        for r in aggregated_results
    }

    # Fechas hábiles bancarias chilenas estrictamente posteriores al último dato histórico
    future_dates = (
        _generate_chilean_business_days(pd.Timestamp(df_engineered.index.max()), h)
        .strftime("%Y-%m-%d")
        .tolist()
    )

    future_upper = [float(val + q_conformal[t]) for t, val in enumerate(future_forecast)]
    future_lower = [float(max(0.0, val - q_conformal[t])) for t, val in enumerate(future_forecast)]

    return {
        "winner": winner_name,
        "winner_metrics": winner_metrics,
        "winner_xai": winner_xai,
        "scoreboard": scoreboard,
        "cv_folds": k_eff,
        "test_dates": dates_plot,
        "actual_values": actuals_plot,
        "forecast_values": forecast_plot,
        "confidence_upper": padding + confidence_upper,
        "confidence_lower": padding + confidence_lower,
        "all_forecasts": all_forecasts,
        "future_dates": future_dates,
        "future_forecast": future_forecast,
        "future_upper": future_upper,
        "future_lower": future_lower,
    }


if __name__ == "__main__":
    from backend.data.ingestion import get_tab_data
    from backend.features.engineering import build_features

    df_raw = get_tab_data()
    df_feats = build_features(df_raw.tail(1000))

    torneo = run_automl_tournament(df_feats)
    logger.info("Ganador del torneo AutoML: %s (MAE: %.4f)", torneo["winner"], torneo["winner_metrics"]["mae"])

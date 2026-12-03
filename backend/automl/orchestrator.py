import inspect
import json
import math
import os
import sys
import threading
from datetime import datetime

import numpy as np
import pandas as pd

# Asegurar importe local
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.statistical_models import train_arima, train_holt_winters, train_theta
from models.prophet_model import train_prophet, _generate_chilean_business_days
from models.boost_models import train_xgboost, train_lightgbm, train_catboost, train_elasticnet
from models.advanced_dl import train_nbeats
from models.lstm_keras import train_lstm_keras
from models.lstm_torch import train_lstm_torch
from backend.utils.file_io import atomic_write_json, backup_corrupt_file
from backend.utils.reproducibility import set_global_seed

LOG_FILE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "automl_history.json",
)
_history_lock = threading.RLock()


def get_tournament_history():
    """Retorna el historial completo de torneos desde el archivo JSON persistente de forma thread-safe."""
    with _history_lock:
        if os.path.exists(LOG_FILE_PATH):
            try:
                with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                backup_corrupt_file(LOG_FILE_PATH)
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

    with _history_lock:
        history = get_tournament_history()
        history.append(log_entry)

        try:
            atomic_write_json(LOG_FILE_PATH, history, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"Error escribiendo el log del torneo: {e}")


def _resolve_model_display_name(model_func) -> str:
    """Normaliza el nombre del modelo a partir de la función de entrenamiento."""
    name = model_func.__name__.replace("train_", "").replace("_model", "").upper()
    if name == "ADVANCED_DL":
        name = "N-BEATS (NeuralForecast)"
    elif name == "STATISTICAL_MODELS":
        name = "ARIMA"
    elif name == "CATBOOST":
        name = "CatBoost (Optuna)"
    elif name == "ELASTICNET":
        name = "ElasticNet (Optuna)"
    elif name == "THETA":
        name = "Theta Method"

    if "KERAS" in name:
        name = "LSTM (Keras)"
    elif "TORCH" in name:
        name = "LSTM (PyTorch)"
    return name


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


def run_automl_tournament(
    df_engineered: pd.DataFrame,
    horizon: int = 30,
    timeout: int = 300,
    log_callback=None,
    seed: int = 42,
) -> dict:
    """
    Ejecuta validación cruzada temporal Expanding-Window Walk-Forward CV sobre los 11 modelos,
    selecciona al ganador por MAE promedio CV con desempate determinista, calibra intervalos
    Split Conformal al 95%, expone XAI (winner_xai) y reentrena al 100% para pronóstico futuro.
    """
    import concurrent.futures

    set_global_seed(seed)

    n_total = len(df_engineered)
    h = int(horizon)
    if h <= 0 or n_total <= h:
        raise ValueError(
            f"Serie insuficiente ({n_total} filas) para evaluar el horizonte solicitado ({h})."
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
    model_specs = [
        {"func": train_arima, "input_type": "df" if has_exog_cols else "series"},
        {"func": train_prophet, "input_type": "df"},
        {"func": train_holt_winters, "input_type": "series"},
        {"func": train_theta, "input_type": "series"},
        {"func": train_xgboost, "input_type": "df"},
        {"func": train_lightgbm, "input_type": "df"},
        {"func": train_catboost, "input_type": "df"},
        {"func": train_elasticnet, "input_type": "df"},
        {"func": train_nbeats, "input_type": "df"},
        {"func": train_lstm_keras, "input_type": "df"},
        {"func": train_lstm_torch, "input_type": "df"},
    ]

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

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=11)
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
                fut = executor.submit(run_safe, func, *args, **kwargs)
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
        last_res = folds_map[last_fold_idx]
        aggregated_results.append(
            {
                "model_name": m_name,
                "mae": avg_mae,
                "rmse": avg_rmse,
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
        "picp_95": picp_95,
        "winkler_score": winkler_score,
    }
    winner_xai = {
        "params": winner_params,
        "feature_importances": winner_fi,
    }

    scoreboard = [
        {"model": r["model_name"], "mae": r["mae"], "rmse": r["rmse"]}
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
    from data.ingestion import get_tab_data
    from features.engineering import build_features

    df_raw = get_tab_data()
    df_feats = build_features(df_raw.tail(1000))

    torneo = run_automl_tournament(df_feats)
    print("============== GANADOR DEL TORNEO AUTOML ==============")
    print(f"Modelo Ganador: {torneo['winner']}")
    print(f"MAE: {torneo['winner_metrics']['mae']:.4f}")
    print("Mejores Puntajes:")
    for score in torneo["scoreboard"]:
        print(f" - {score['model']}: MAE {score['mae']:.4f}")

import pandas as pd
import sys
import os
import json
import threading
from datetime import datetime

# Asegurar importe local
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.statistical_models import train_arima, train_holt_winters, train_theta
from models.prophet_model import train_prophet, _generate_chilean_business_days
from models.boost_models import train_xgboost, train_lightgbm, train_catboost, train_elasticnet
from models.advanced_dl import train_nbeats
from models.lstm_keras import train_lstm_keras
from models.lstm_torch import train_lstm_torch
from backend.utils.file_io import atomic_write_json, backup_corrupt_file

LOG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "automl_history.json")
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


def log_tournament_results(winner_name: str, winner_metrics: dict, params: dict, scoreboard: list):
    """Guarda un registro JSON persistente y atómico de los hiperparámetros y métricas de la ejecución."""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "model_name": winner_name,
        "metrics": winner_metrics,
        "params": params,
        "scoreboard": scoreboard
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
    name = model_func.__name__.replace('train_', '').replace('_model', '').upper()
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


def run_automl_tournament(df_engineered: pd.DataFrame, horizon: int = 30, timeout: int = 300, log_callback=None) -> dict:
    """
    Ejecuta validación cruzada temporal Expanding-Window Walk-Forward CV sobre los 11 modelos,
    selecciona al ganador por MAE promedio CV, conserva el último pliegue para backtest y
    reentrena sobre el 100% de la serie para emitir pronóstico futuro en días hábiles chilenos.
    """
    import concurrent.futures
    import numpy as np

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
            res['model_name'] = name
            if 'error' in res:
                _safe_log(f"❌ [Modelo] {name} finalizó con error: {res['error']}")
            else:
                _safe_log(f"✅ [Modelo] {name} entrenado con éxito (MAE: {res['mae']:.4f} | RMSE: {res['rmse']:.4f})")
            return res
        except Exception as e:
            _safe_log(f"❌ [Modelo] Error imprevisto en {name}: {str(e)}")
            return {'model_name': name, 'error': str(e)}

    model_specs = [
        {"func": train_arima, "input_type": "series", "supports_timeout": False},
        {"func": train_prophet, "input_type": "df", "supports_timeout": False},
        {"func": train_holt_winters, "input_type": "series", "supports_timeout": False},
        {"func": train_theta, "input_type": "series", "supports_timeout": False},
        {"func": train_xgboost, "input_type": "df", "supports_timeout": True},
        {"func": train_lightgbm, "input_type": "df", "supports_timeout": True},
        {"func": train_catboost, "input_type": "df", "supports_timeout": True},
        {"func": train_elasticnet, "input_type": "df", "supports_timeout": True},
        {"func": train_nbeats, "input_type": "df", "supports_timeout": False},
        {"func": train_lstm_keras, "input_type": "df", "supports_timeout": True},
        {"func": train_lstm_torch, "input_type": "df", "supports_timeout": True},
    ]

    # Diccionario por nombre normalizado -> lista de resultados por pliegue
    fold_results_by_model: dict[str, dict[int, dict]] = {}
    spec_by_name: dict[str, dict] = {}
    fold_wait_timeout = max(float(timeout) + 30.0, float(timeout) * 2.0) if timeout is not None else None

    for fold_idx, split_k in enumerate(splits):
        df_train_k = df_engineered.iloc[:split_k]
        df_test_k = df_engineered.iloc[split_k : split_k + h]
        series_train_k = df_train_k['Tasa_TAB']
        series_test_k = df_test_k['Tasa_TAB']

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
                kwargs = {"timeout": timeout} if spec["supports_timeout"] else {}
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
                        and 'error' not in res
                        and res.get('mae') is not None
                        and res.get('rmse') is not None
                        and np.isfinite(res['mae'])
                        and np.isfinite(res['rmse'])
                        and isinstance(res.get('forecast'), list)
                        and len(res['forecast']) == len(df_test_k)
                    ):
                        m_name = res['model_name']
                        fold_results_by_model.setdefault(m_name, {})[fold_idx] = res
            except concurrent.futures.TimeoutError:
                timed_out = True
                _safe_log(f"⏱️ [Walk-Forward CV] Timeout global alcanzado en pliegue {fold_idx + 1}/{k_eff}.")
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
        avg_mae = float(np.mean([r['mae'] for r in valid_folds]))
        avg_rmse = float(np.mean([r['rmse'] for r in valid_folds]))
        last_res = folds_map[last_fold_idx]
        aggregated_results.append(
            {
                'model_name': m_name,
                'mae': avg_mae,
                'rmse': avg_rmse,
                'params': last_res.get('params', {}),
                'last_forecast': [float(v) for v in last_res['forecast']],
                'spec': spec_by_name[m_name],
            }
        )

    if not aggregated_results:
        raise ValueError("Todos los modelos en competencia arrojaron error. No es posible seleccionar un ganador.")

    # Ordenar por MAE promedio CV (menor es mejor) con desempate determinista
    aggregated_results = sorted(
        aggregated_results, key=lambda x: (x['mae'], x['rmse'], x['model_name'])
    )

    winner_entry = aggregated_results[0]
    winner_name = winner_entry['model_name']
    winner_metrics = {'rmse': winner_entry['rmse'], 'mae': winner_entry['mae']}
    winner_params = winner_entry['params']

    scoreboard = [
        {'model': r['model_name'], 'mae': r['mae'], 'rmse': r['rmse']}
        for r in aggregated_results
    ]

    # Registrar ejecución en el historial persistente
    log_tournament_results(winner_name, winner_metrics, winner_params, scoreboard)

    # Reentrenar ganador sobre el 100% de la serie con fallback ordenado al siguiente del scoreboard
    future_forecast = None
    for candidate in aggregated_results:
        spec = candidate['spec']
        func = spec['func']
        c_name = candidate['model_name']
        _safe_log(
            f"🚀 [Futuro] Reentrenando {c_name} sobre el 100% de la serie ({n_total} filas) para horizonte h={h}..."
        )
        try:
            if spec['input_type'] == 'series':
                res_fut = func(df_engineered['Tasa_TAB'], test_series=None, horizon=h)
            else:
                fut_kwargs = {'df_test': None, 'horizon': h}
                if spec['supports_timeout']:
                    fut_kwargs['timeout'] = timeout
                res_fut = func(df_engineered, **fut_kwargs)

            if (
                isinstance(res_fut, dict)
                and 'error' not in res_fut
                and isinstance(res_fut.get('forecast'), list)
                and len(res_fut['forecast']) == h
                and np.all(np.isfinite(res_fut['forecast']))
            ):
                future_forecast = [float(v) for v in res_fut['forecast']]
                _safe_log(f"✅ [Futuro] Pronóstico futuro generado con {c_name} ({h} días hábiles).")
                break

            err_msg = (
                res_fut.get('error', 'pronóstico inválido o longitud incompatible')
                if isinstance(res_fut, dict)
                else 'respuesta inválida'
            )
            _safe_log(f"⚠️ [Futuro] {c_name} falló en reentrenamiento 100% ({err_msg}). Intentando siguiente modelo...")
        except Exception as exc:
            _safe_log(f"⚠️ [Futuro] Excepción al reentrenar {c_name} al 100%: {exc}. Intentando siguiente modelo...")

    if future_forecast is None:
        raise ValueError("Todos los modelos del scoreboard fallaron al generar el pronóstico futuro.")

    # Generar data de ploteo expandida (último año real) alineada al último pliegue
    tail_len = min(n_total, 365)
    df_plot = df_engineered.iloc[-tail_len:]
    dates_plot = df_plot.index.strftime('%Y-%m-%d').tolist()
    actuals_plot = df_plot['Tasa_TAB'].tolist()

    padding = [None] * max(0, len(df_plot) - h)
    winner_forecast = winner_entry['last_forecast']
    forecast_plot = padding + winner_forecast

    winner_mae = winner_entry['mae']
    confidence_upper = []
    confidence_lower = []
    for t, val in enumerate(winner_forecast):
        spread = 1.96 * winner_mae * np.sqrt(t + 1)
        confidence_upper.append(float(val + spread))
        confidence_lower.append(float(max(0.0, val - spread)))

    all_forecasts = {
        r['model_name']: padding + r['last_forecast']
        for r in aggregated_results
    }

    # Fechas hábiles bancarias chilenas estrictamente posteriores al último dato histórico
    future_dates = (
        _generate_chilean_business_days(pd.Timestamp(df_engineered.index.max()), h)
        .strftime('%Y-%m-%d')
        .tolist()
    )

    future_upper = []
    future_lower = []
    for t, val in enumerate(future_forecast):
        spread = 1.96 * winner_mae * np.sqrt(t + 1)
        future_upper.append(float(val + spread))
        future_lower.append(float(max(0.0, val - spread)))

    return {
        'winner': winner_name,
        'winner_metrics': winner_metrics,
        'scoreboard': scoreboard,
        'cv_folds': k_eff,
        'test_dates': dates_plot,
        'actual_values': actuals_plot,
        'forecast_values': forecast_plot,
        'confidence_upper': padding + confidence_upper,
        'confidence_lower': padding + confidence_lower,
        'all_forecasts': all_forecasts,
        'future_dates': future_dates,
        'future_forecast': future_forecast,
        'future_upper': future_upper,
        'future_lower': future_lower,
    }

if __name__ == "__main__":
    from data.ingestion import get_tab_data
    from features.engineering import build_features
    
    df_raw = get_tab_data()
    # Para ser rápidos probamos con los ultimos ~3 años
    df_feats = build_features(df_raw.tail(1000)) 
    
    torneo = run_automl_tournament(df_feats)
    print("============== GANADOR DEL TORNEO AUTOML ==============")
    print(f"Modelo Ganador: {torneo['winner']}")
    print(f"MAE: {torneo['winner_metrics']['mae']:.4f}")
    print(f"Mejores Puntajes:")
    for score in torneo['scoreboard']:
        print(f" - {score['model']}: MAE {score['mae']:.4f}")


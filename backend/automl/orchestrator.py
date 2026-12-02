import pandas as pd
import sys
import os
import json
from datetime import datetime

# Asegurar importe local
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.statistical_models import train_arima, train_holt_winters, train_theta
from models.prophet_model import train_prophet
from models.boost_models import train_xgboost, train_lightgbm, train_catboost, train_elasticnet
from models.advanced_dl import train_nbeats
from models.lstm_keras import train_lstm_keras
from models.lstm_torch import train_lstm_torch

LOG_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "automl_history.json")

def get_tournament_history():
    """Retorna el historial completo de torneos desde el archivo JSON persistente."""
    if os.path.exists(LOG_FILE_PATH):
        try:
            with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def log_tournament_results(winner_name: str, winner_metrics: dict, params: dict, scoreboard: list):
    """Guarda un registro JSON persistente de los hiperparámetros y métricas de la ejecución."""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "model_name": winner_name,
        "metrics": winner_metrics,
        "params": params,
        "scoreboard": scoreboard
    }
    
    history = get_tournament_history()
    history.append(log_entry)
    
    try:
        with open(LOG_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        print(f"Error escribiendo el log del torneo: {e}")

def run_automl_tournament(df_engineered: pd.DataFrame, horizon: int = 30, timeout: int = 300, log_callback=None) -> dict:
    """
    Toma el dataframe final limpio con features.
    Divide en Train/Test y lanza a competir concurrentemente a todos los modelos.
    Retorna los resultados y métricas del modelo ganador, incluyendo intervalos y curvas comparativas.
    """
    import concurrent.futures
    import numpy as np
    
    # Corte dinámico en base al horizonte
    split_index = len(df_engineered) - horizon
    df_train = df_engineered.iloc[:split_index]
    df_test = df_engineered.iloc[split_index:]
    
    series_train = df_train['Tasa_TAB']
    series_test = df_test['Tasa_TAB']
    
    def run_safe(model_func, *args, **kwargs):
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
        
        # Formatear nombres legibles
        if "KERAS" in name:
            name = "LSTM (Keras)"
        elif "TORCH" in name:
            name = "LSTM (PyTorch)"
            
        if log_callback:
            log_callback(f"🧠 [Modelo] Iniciando entrenamiento de {name}...")
        try:
            res = model_func(*args, **kwargs)
            # Normalizar nombre en el resultado
            res['model_name'] = name
            if 'error' in res:
                if log_callback:
                    log_callback(f"❌ [Modelo] {name} finalizó con error: {res['error']}")
            else:
                if log_callback:
                    log_callback(f"✅ [Modelo] {name} entrenado con éxito (MAE: {res['mae']:.4f} | RMSE: {res['rmse']:.4f})")
            return res
        except Exception as e:
            if log_callback:
                log_callback(f"❌ [Modelo] Error imprevisto en {name}: {str(e)}")
            return {'model_name': name, 'error': str(e)}

    # Definir lista de tareas de entrenamiento asíncronas
    tasks = [
        (train_arima, (series_train, series_test)),
        (train_prophet, (df_train, df_test)),
        (train_holt_winters, (series_train, series_test)),
        (train_theta, (series_train, series_test)),
        (train_xgboost, (df_train, df_test), {'timeout': timeout}),
        (train_lightgbm, (df_train, df_test), {'timeout': timeout}),
        (train_catboost, (df_train, df_test), {'timeout': timeout}),
        (train_elasticnet, (df_train, df_test), {'timeout': timeout}),
        (train_nbeats, (df_train, df_test)),
        (train_lstm_keras, (df_train, df_test), {'timeout': timeout}),
        (train_lstm_torch, (df_train, df_test), {'timeout': timeout})
    ]
    
    results = []
    
    # Lanzar ThreadPoolExecutor para paralelismo real sobre solvers compilados y red
    with concurrent.futures.ThreadPoolExecutor(max_workers=11) as executor:
        futures = []
        for task in tasks:
            func, args = task[0], task[1]
            kwargs = task[2] if len(task) > 2 else {}
            futures.append(executor.submit(run_safe, func, *args, **kwargs))
            
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            if 'error' not in res:
                results.append(res)
                
    if not results:
        raise ValueError("Todos los modelos en competencia arrojaron error. No es posible seleccionar un ganador.")
        
    # Ordenar por MAE (Menos es mejor)
    results = sorted(results, key=lambda x: x['mae'])
    
    winner_name = results[0]['model_name']
    winner_metrics = {'rmse': results[0]['rmse'], 'mae': results[0]['mae']}
    winner_params = results[0].get('params', {})
    
    scoreboard = [{'model': r['model_name'], 'mae': r['mae'], 'rmse': r['rmse']} for r in results]
    
    # Registrar ejecución en el historial persistente
    log_tournament_results(winner_name, winner_metrics, winner_params, scoreboard)
    
    # Generar data de ploteo expandida (último año real)
    tail_len = min(len(df_engineered), 365)
    df_plot = df_engineered.iloc[-tail_len:]
    dates_plot = df_plot.index.strftime('%Y-%m-%d').tolist()
    actuals_plot = df_plot['Tasa_TAB'].tolist()
    
    # Rellenar con nulos atrás para que el gráfico caiga justo en la misma ventana de test
    padding = [None] * (len(df_plot) - len(df_test))
    forecast_plot = padding + results[0]['forecast']
    
    # Generar cono de incertidumbre analítico para el ganador
    winner_forecast = results[0]['forecast']
    winner_mae = results[0]['mae']
    
    confidence_upper = []
    confidence_lower = []
    for t, val in enumerate(winner_forecast):
        # El error aumenta con la raíz del tiempo transcurrido (t + 1)
        spread = 1.96 * winner_mae * np.sqrt(t + 1)
        confidence_upper.append(float(val + spread))
        confidence_lower.append(float(max(0.0, val - spread)))
        
    # Recolectar trayectorias de todos los modelos para la comparación interactiva
    all_forecasts = {}
    for r in results:
        all_forecasts[r['model_name']] = padding + r['forecast']

    return {
        'winner': winner_name,
        'winner_metrics': winner_metrics,
        'scoreboard': scoreboard,
        'test_dates': dates_plot,
        'actual_values': actuals_plot,
        'forecast_values': forecast_plot,
        'confidence_upper': padding + confidence_upper,
        'confidence_lower': padding + confidence_lower,
        'all_forecasts': all_forecasts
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


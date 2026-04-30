import pandas as pd
import sys
import os
import json
from datetime import datetime

# Asegurar importe local
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.statistical_models import train_arima, train_holt_winters
from models.prophet_model import train_prophet
from models.boost_models import train_xgboost, train_lightgbm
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

def run_automl_tournament(df_engineered: pd.DataFrame, timeout: int = 300) -> dict:
    """
    Toma el dataframe final limpio con features.
    Divide en Train/Test y lanza a competir paralela/secuencialmente a todos los modelos.
    Retorna los resultados y métricas del modelo ganador.
    El parámetro timeout (segundos) limita el tiempo de entrenamiento de modelos pesados.
    """
    # Hacer split temporal (ejemplo: aguantar los últimos 30 días para test)
    split_index = len(df_engineered) - 30
    df_train = df_engineered.iloc[:split_index]
    df_test = df_engineered.iloc[split_index:]
    
    series_train = df_train['Tasa_TAB']
    series_test = df_test['Tasa_TAB']
    
    results = []
    
    print("[AutoML] Entrenando ARIMA...")
    res_arima = train_arima(series_train, series_test)
    if 'error' not in res_arima: results.append(res_arima)
        
    print("[AutoML] Entrenando Prophet...")
    res_prophet = train_prophet(df_train, df_test)
    if 'error' not in res_prophet: results.append(res_prophet)
        
    print("[AutoML] Entrenando Holt-Winters...")
    res_hw = train_holt_winters(series_train, series_test)
    if 'error' not in res_hw: results.append(res_hw)
        
    print("[AutoML] Entrenando XGBoost con hiper-optimización Optuna (10 iteraciones)...")
    res_xgb = train_xgboost(df_train, df_test, timeout=timeout)
    if 'error' not in res_xgb: results.append(res_xgb)
        
    print("[AutoML] Entrenando LightGBM con hiper-optimización Optuna (10 iteraciones)...")
    res_lgbm = train_lightgbm(df_train, df_test, timeout=timeout)
    if 'error' not in res_lgbm: results.append(res_lgbm)
        
    print("[AutoML] Entrenando N-BEATS (NeuralForecast State of The Art)...")
    res_nbeats = train_nbeats(df_train, df_test) # N-BEATS no soporta timeout directo fácil aquí, usa max_steps
    if 'error' not in res_nbeats: results.append(res_nbeats)
        
    print("[AutoML] Entrenando LSTM Keras (TensorFlow)...")
    res_keras = train_lstm_keras(df_train, df_test, timeout=timeout)
    if 'error' not in res_keras: results.append(res_keras)
        
    print("[AutoML] Entrenando LSTM Puro (PyTorch)...")
    res_torch = train_lstm_torch(df_train, df_test, timeout=timeout)
    if 'error' not in res_torch: results.append(res_torch)

        
    # Ordenar resultados por MAE (Error Medio Absoluto, menos es mejor)
    results = sorted(results, key=lambda x: x['mae'])
    
    # Extraer los datos del ganador
    winner_name = results[0]['model_name']
    winner_metrics = {'rmse': results[0]['rmse'], 'mae': results[0]['mae']}
    
    # Algunas funciones de mock no devuelven params, asegurar que haya una estructura default
    winner_params = results[0].get('params', {})
    
    scoreboard = [{'model': r['model_name'], 'mae': r['mae'], 'rmse': r['rmse']} for r in results]
    
    # Registrar ejecución en el historial JSON
    log_tournament_results(winner_name, winner_metrics, winner_params, scoreboard)
    
    # Generar data de ploteo expandida (últimos 365 días reales para que el chart se vea íntegro)
    tail_len = min(len(df_engineered), 365)
    df_plot = df_engineered.iloc[-tail_len:]
    dates_plot = df_plot.index.strftime('%Y-%m-%d').tolist()
    actuals_plot = df_plot['Tasa_TAB'].tolist()
    
    # El test set fue los últimos len(df_test) días.
    # El forecast ganador lo rellenamos con nulos atrás para que el gráfico caiga justo en la misma línea de tiempo final.
    padding = [None] * (len(df_plot) - len(df_test))
    forecast_plot = padding + results[0]['forecast']

    return {
        'winner': winner_name,
        'winner_metrics': winner_metrics,
        'scoreboard': scoreboard,
        'test_dates': dates_plot,
        'actual_values': actuals_plot,
        'forecast_values': forecast_plot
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


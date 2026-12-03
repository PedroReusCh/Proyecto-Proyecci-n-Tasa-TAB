import pytest
import os
import json
import pandas as pd
from datetime import datetime
from backend.automl.orchestrator import log_tournament_results, get_tournament_history, LOG_FILE_PATH, run_automl_tournament

def test_log_tournament_results(monkeypatch):
    test_log_path = "test_automl_history.json"
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", test_log_path)
    
    # Crear archivo dummy para forzar cobertura del remove
    with open(test_log_path, "w") as f: f.write("")
    if os.path.exists(test_log_path):
        os.remove(test_log_path)
        
    winner_name = "XGBoost"
    winner_metrics = {"mae": 0.1, "rmse": 0.15}
    params = {"n_estimators": 100}
    scoreboard = [{"model": "XGBoost", "mae": 0.1, "rmse": 0.15}]
    
    log_tournament_results(winner_name, winner_metrics, params, scoreboard)
    
    history = get_tournament_history()
    assert len(history) == 1
    assert history[0]["model_name"] == "XGBoost"
    assert history[0]["metrics"]["mae"] == 0.1
    assert history[0]["params"]["n_estimators"] == 100
    
    # Añadir otro para probar append
    log_tournament_results("Prophet", {"mae": 0.2, "rmse": 0.25}, {}, [])
    history2 = get_tournament_history()
    assert len(history2) == 2
    assert history2[1]["model_name"] == "Prophet"
    
    if os.path.exists(test_log_path):
        os.remove(test_log_path)

def test_log_tournament_results_file_error(monkeypatch):
    # Probar que si no se puede escribir, no crashea
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", "/dev/null/forbidden")
    # Este log no debería hacer crash
    log_tournament_results("Prophet", {"mae": 0.2, "rmse": 0.25}, {}, [])

def test_get_tournament_history_empty(monkeypatch):
    test_log_path = "non_existent_history.json"
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", test_log_path)
    
    history = get_tournament_history()
    assert history == []

def test_get_tournament_history_corrupt(monkeypatch):
    test_log_path = "corrupt_history.json"
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", test_log_path)
    
    with open(test_log_path, "w") as f:
        f.write("not valid json")
        
    history = get_tournament_history()
    assert history == []
    
    if os.path.exists(test_log_path):
        os.remove(test_log_path)

def test_run_automl_tournament(monkeypatch, tmp_path):
    test_log_path = str(tmp_path / "test_automl_history.json")
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", test_log_path)

    # Crear dataframe dummy
    dates = pd.date_range("2020-01-01", periods=100)
    df = pd.DataFrame({"Tasa_TAB": range(100)}, index=dates)

    # Mocks para modelos con nombres de función alineados a la nomenclatura real
    def mock_model_success(name, mae, rmse):
        def mock_func(*args, **kwargs):
            test_arg = args[1] if len(args) > 1 else kwargs.get("df_test", kwargs.get("test_series"))
            h = len(test_arg) if test_arg is not None else int(kwargs.get("horizon", 30))
            return {
                'model_name': name,
                'mae': None if test_arg is None else mae,
                'rmse': None if test_arg is None else rmse,
                'forecast': [1.0] * h,
                'params': {'p': 1},
            }
        # Convertir "Theta Method" -> "theta", "LSTM PyTorch" -> "lstm_torch"
        clean_name = name.lower().replace(' ', '_').replace('-', '').replace('(', '').replace(')', '')
        mock_func.__name__ = f"train_{clean_name}"
        return mock_func

    def mock_model_error(*args, **kwargs):
        return {'error': 'failed'}
    mock_model_error.__name__ = "train_lstm_keras"

    monkeypatch.setattr("backend.automl.orchestrator.train_arima", mock_model_success("arima", 0.5, 0.6))
    monkeypatch.setattr("backend.automl.orchestrator.train_prophet", mock_model_success("prophet", 0.4, 0.5))
    monkeypatch.setattr("backend.automl.orchestrator.train_holt_winters", mock_model_success("holt_winters", 0.6, 0.7))
    monkeypatch.setattr("backend.automl.orchestrator.train_theta", mock_model_success("theta", 0.7, 0.8))
    monkeypatch.setattr("backend.automl.orchestrator.train_xgboost", mock_model_success("xgboost", 0.2, 0.3))
    monkeypatch.setattr("backend.automl.orchestrator.train_lightgbm", mock_model_success("lightgbm", 0.1, 0.2)) # GANADOR
    monkeypatch.setattr("backend.automl.orchestrator.train_catboost", mock_model_success("catboost", 0.35, 0.45))
    monkeypatch.setattr("backend.automl.orchestrator.train_elasticnet", mock_model_success("elasticnet", 0.45, 0.55))
    monkeypatch.setattr("backend.automl.orchestrator.train_nbeats", mock_model_success("nbeats", 0.3, 0.4))
    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_keras", mock_model_error) # ERROR INTENCIONAL
    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_torch", mock_model_success("lstm_torch", 0.8, 0.9))

    result = run_automl_tournament(df)

    assert result['winner'] == 'LightGBM (Optuna)'
    assert result['winner_metrics']['mae'] == 0.1
    assert len(result['scoreboard']) == 11 # Keras falló, 12 - 1 = 11
    assert result['cv_folds'] >= 1
    assert len(result['future_forecast']) == 30
    assert len(result['future_dates']) == 30

    history = get_tournament_history()
    assert len(history) == 1
    assert history[0]["model_name"] == "LightGBM (Optuna)"
    assert history[0]["params"]["p"] == 1

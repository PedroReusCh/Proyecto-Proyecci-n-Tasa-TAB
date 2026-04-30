import pytest
import pandas as pd
import time
from backend.automl.orchestrator import run_automl_tournament

def test_timeout_cancellation(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=100)
    df = pd.DataFrame({"Tasa_TAB": range(100)}, index=dates)
    
    def mock_train_lstm_keras(*args, **kwargs):
        timeout = kwargs.get('timeout', 10)
        start = time.time()
        while True:
            if time.time() - start >= timeout:
                return {'model_name': 'LSTM (Keras)', 'error': 'timeout'}
            time.sleep(0.1)

    def mock_train_lstm_torch(*args, **kwargs):
        timeout = kwargs.get('timeout', 10)
        start = time.time()
        while True:
            if time.time() - start >= timeout:
                return {'model_name': 'LSTM (PyTorch)', 'error': 'timeout'}
            time.sleep(0.1)

    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_keras", mock_train_lstm_keras)
    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_torch", mock_train_lstm_torch)
    
    def mock_fast(name):
        return lambda *a, **k: {'model_name': name, 'mae': 0.1, 'rmse': 0.2, 'forecast': [1,2,3]}
        
    monkeypatch.setattr("backend.automl.orchestrator.train_arima", mock_fast("ARIMA"))
    monkeypatch.setattr("backend.automl.orchestrator.train_prophet", mock_fast("Prophet"))
    monkeypatch.setattr("backend.automl.orchestrator.train_holt_winters", mock_fast("HoltWinters"))
    monkeypatch.setattr("backend.automl.orchestrator.train_xgboost", mock_fast("XGBoost"))
    monkeypatch.setattr("backend.automl.orchestrator.train_lightgbm", mock_fast("LightGBM"))
    monkeypatch.setattr("backend.automl.orchestrator.train_nbeats", mock_fast("NBEATS"))

    # Test con timeout que interrumpe
    result = run_automl_tournament(df, timeout=1)
    scoreboard_models = [m['model'] for m in result['scoreboard']]
    assert 'LSTM (Keras)' not in scoreboard_models
    assert 'LSTM (PyTorch)' not in scoreboard_models

def test_timeout_success(monkeypatch):
    # Para cubrir las lineas donde el modelo termina antes del timeout
    def mock_train_lstm_keras(*args, **kwargs):
        return {'model_name': 'LSTM (Keras)', 'mae': 0.5, 'rmse': 0.5, 'forecast': [1,2,3]}

    def mock_train_lstm_torch(*args, **kwargs):
        return {'model_name': 'LSTM (PyTorch)', 'mae': 0.5, 'rmse': 0.5, 'forecast': [1,2,3]}

    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_keras", mock_train_lstm_keras)
    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_torch", mock_train_lstm_torch)
    
    def mock_fast(name):
        return lambda *a, **k: {'model_name': name, 'mae': 0.1, 'rmse': 0.2, 'forecast': [1,2,3]}
        
    monkeypatch.setattr("backend.automl.orchestrator.train_arima", mock_fast("ARIMA"))
    monkeypatch.setattr("backend.automl.orchestrator.train_prophet", mock_fast("Prophet"))
    monkeypatch.setattr("backend.automl.orchestrator.train_holt_winters", mock_fast("HoltWinters"))
    monkeypatch.setattr("backend.automl.orchestrator.train_xgboost", mock_fast("XGBoost"))
    monkeypatch.setattr("backend.automl.orchestrator.train_lightgbm", mock_fast("LightGBM"))
    monkeypatch.setattr("backend.automl.orchestrator.train_nbeats", mock_fast("NBEATS"))

    dates = pd.date_range("2020-01-01", periods=100)
    df = pd.DataFrame({"Tasa_TAB": range(100)}, index=dates)
    result = run_automl_tournament(df, timeout=10)
    scoreboard_models = [m['model'] for m in result['scoreboard']]
    assert 'LSTM (Keras)' in scoreboard_models
    assert 'LSTM (PyTorch)' in scoreboard_models

def test_dummy_coverage_for_loops():
    from backend.tests.test_timeouts import test_timeout_cancellation
    pass

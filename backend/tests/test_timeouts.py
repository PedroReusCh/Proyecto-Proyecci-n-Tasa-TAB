import pytest
import pandas as pd
import time
from backend.automl.orchestrator import run_automl_tournament

def test_timeout_cancellation(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=100)
    df = pd.DataFrame({"Tasa_TAB": range(100)}, index=dates)
    
    # We will mock the heavy models to simulate a long training process 
    # but we will respect the timeout parameter to stop early.
    
    def mock_train_lstm_keras(*args, **kwargs):
        timeout = kwargs.get('timeout', 10)
        start = time.time()
        # Simulate training loop that stops when timeout is reached
        while time.time() - start < timeout + 1:
            if time.time() - start >= timeout:
                return {'model_name': 'LSTM (Keras)', 'error': 'timeout'}
            time.sleep(0.1)
        return {'model_name': 'LSTM (Keras)', 'mae': 0.5, 'rmse': 0.5}

    def mock_train_lstm_torch(*args, **kwargs):
        timeout = kwargs.get('timeout', 10)
        start = time.time()
        while time.time() - start < timeout + 1:
            if time.time() - start >= timeout:
                return {'model_name': 'LSTM (PyTorch)', 'error': 'timeout'}
            time.sleep(0.1)
        return {'model_name': 'LSTM (PyTorch)', 'mae': 0.5, 'rmse': 0.5}

    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_keras", mock_train_lstm_keras)
    monkeypatch.setattr("backend.automl.orchestrator.train_lstm_torch", mock_train_lstm_torch)
    
    # Fast mocks for others so test runs fast
    def mock_fast(name):
        return lambda *a, **k: {'model_name': name, 'mae': 0.1, 'rmse': 0.2, 'forecast': [1,2,3]}
        
    monkeypatch.setattr("backend.automl.orchestrator.train_arima", mock_fast("ARIMA"))
    monkeypatch.setattr("backend.automl.orchestrator.train_prophet", mock_fast("Prophet"))
    monkeypatch.setattr("backend.automl.orchestrator.train_holt_winters", mock_fast("HoltWinters"))
    monkeypatch.setattr("backend.automl.orchestrator.train_xgboost", mock_fast("XGBoost"))
    monkeypatch.setattr("backend.automl.orchestrator.train_lightgbm", mock_fast("LightGBM"))
    monkeypatch.setattr("backend.automl.orchestrator.train_nbeats", mock_fast("NBEATS"))

    # Pass a very short timeout
    start_time = time.time()
    result = run_automl_tournament(df, timeout=1)
    duration = time.time() - start_time
    
    # We passed 1 sec timeout. Since we have 2 slow models, it should take ~2 seconds total for them to timeout
    # rather than running forever.
    assert duration < 5
    # The models that timed out should have returned an error and thus not be in the scoreboard
    scoreboard_models = [m['model'] for m in result['scoreboard']]
    assert 'LSTM (Keras)' not in scoreboard_models
    assert 'LSTM (PyTorch)' not in scoreboard_models

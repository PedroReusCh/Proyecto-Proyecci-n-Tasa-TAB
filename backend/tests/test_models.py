import pytest
import pandas as pd
import numpy as np
import time

from backend.models.statistical_models import train_arima, train_holt_winters
from backend.models.prophet_model import train_prophet
from backend.models.boost_models import train_xgboost, train_lightgbm, _optimize_xgboost, _optimize_lightgbm
from backend.models.advanced_dl import train_nbeats
from backend.models.lstm_keras import train_lstm_keras, TimeoutCallback
from backend.models.lstm_torch import train_lstm_torch

@pytest.fixture
def tiny_data():
    dates = pd.date_range("2020-01-01", periods=50)
    # Hacer una serie con un patron claro para que no fallen por math errors
    y = np.linspace(1, 5, 50) + np.random.normal(0, 0.1, 50)
    # Add dummy feature for boosting models
    df_train = pd.DataFrame({"Tasa_TAB": y, "Dummy_Feature": y * 2}, index=dates)
    df_test = pd.DataFrame({"Tasa_TAB": np.linspace(5.1, 5.5, 5), "Dummy_Feature": np.linspace(5.1, 5.5, 5)*2}, index=pd.date_range("2020-02-20", periods=5))
    return df_train, df_test

def test_train_arima(tiny_data):
    df_train, df_test = tiny_data
    res = train_arima(df_train['Tasa_TAB'], df_test['Tasa_TAB'], order=(1,0,0))
    assert 'error' not in res
    assert 'mae' in res

def test_train_arima_error(tiny_data):
    df_train, df_test = tiny_data
    # Forzamos error con un order invalido o datos nulos
    res = train_arima(pd.Series([np.nan]), df_test['Tasa_TAB'], order=(1,0,0))
    assert 'error' in res

def test_train_holt_winters(tiny_data):
    df_train, df_test = tiny_data
    res = train_holt_winters(df_train['Tasa_TAB'], df_test['Tasa_TAB'])
    assert 'error' not in res
    assert 'mae' in res

def test_train_holt_winters_error(tiny_data):
    df_train, df_test = tiny_data
    res = train_holt_winters(pd.Series([np.nan, np.nan]), df_test['Tasa_TAB'])
    assert 'error' in res

def test_train_prophet(tiny_data):
    df_train, df_test = tiny_data
    # Prophet pide df con index pero internamente lo pasa a ds, y
    df_train_p = df_train.copy()
    df_test_p = df_test.copy()
    res = train_prophet(df_train_p, df_test_p)
    assert 'error' not in res
    assert 'mae' in res

def test_train_prophet_error(tiny_data):
    df_train, df_test = tiny_data
    res = train_prophet(pd.DataFrame({'BadCol': [1]}), df_test)
    assert 'error' in res

def test_optimize_xgboost_logic(tiny_data):
    df_train, df_test = tiny_data
    X_t = df_train.drop(columns=['Tasa_TAB']).values
    y_t = df_train['Tasa_TAB'].values
    best = _optimize_xgboost(X_t, y_t, X_t, y_t, n_trials=1, timeout=1)
    assert 'n_estimators' in best

def test_train_xgboost(tiny_data):
    df_train, df_test = tiny_data
    res = train_xgboost(df_train, df_test, timeout=1)
    assert 'error' not in res
    assert 'mae' in res

def test_train_xgboost_error(tiny_data):
    res = train_xgboost(pd.DataFrame(), pd.DataFrame())
    assert 'error' in res

def test_optimize_lightgbm_logic(tiny_data):
    df_train, df_test = tiny_data
    X_t = df_train.drop(columns=['Tasa_TAB']).values
    y_t = df_train['Tasa_TAB'].values
    best = _optimize_lightgbm(X_t, y_t, X_t, y_t, n_trials=1, timeout=1)
    assert 'n_estimators' in best

def test_train_lightgbm(tiny_data):
    df_train, df_test = tiny_data
    res = train_lightgbm(df_train, df_test, timeout=1)
    assert 'error' not in res
    assert 'mae' in res

def test_train_lightgbm_error(tiny_data):
    res = train_lightgbm(pd.DataFrame(), pd.DataFrame())
    assert 'error' in res

def test_train_nbeats(monkeypatch, tiny_data):
    df_train, df_test = tiny_data
    # Para N-BEATS el mock de neuralforecast es lo mas seguro para no demorar
    class MockNF:
        def __init__(self, *args, **kwargs): pass
        def fit(self, *args, **kwargs): pass
        def predict(self, *args, **kwargs): 
            return pd.DataFrame({'NBEATS': [1,2,3,4,5]})
    monkeypatch.setattr("backend.models.advanced_dl.NeuralForecast", MockNF)
    res = train_nbeats(df_train, df_test)
    assert 'error' not in res
    assert 'mae' in res

def test_train_nbeats_error(tiny_data):
    res = train_nbeats(pd.DataFrame(), pd.DataFrame())
    assert 'error' in res

def test_keras_timeout_callback():
    cb = TimeoutCallback(0)
    cb.on_train_begin()
    class MockModel: stop_training = False
    cb._model = MockModel()
    time.sleep(0.01)
    cb.on_batch_end(0)
    assert cb._model.stop_training is True

def test_train_lstm_keras(monkeypatch, tiny_data):
    df_train, df_test = tiny_data
    # Reducimos seq_length a 3 para que no falte data
    res = train_lstm_keras(df_train, df_test, seq_length=3, timeout=1)
    assert 'error' not in res
    assert 'mae' in res

def test_train_lstm_keras_error(tiny_data):
    res = train_lstm_keras(pd.DataFrame(), pd.DataFrame())
    assert 'error' in res

def test_train_lstm_torch(monkeypatch, tiny_data):
    df_train, df_test = tiny_data
    res = train_lstm_torch(df_train, df_test, seq_length=3, timeout=1)
    assert 'error' not in res
    assert 'mae' in res

def test_train_lstm_torch_timeout_logic(monkeypatch, tiny_data):
    df_train, df_test = tiny_data
    # Pass a very short timeout to trigger the timeout condition in torch loop
    res = train_lstm_torch(df_train, df_test, seq_length=3, timeout=0)
    assert 'error' not in res

def test_train_lstm_torch_error(tiny_data):
    res = train_lstm_torch(pd.DataFrame(), pd.DataFrame())
    assert 'error' in res

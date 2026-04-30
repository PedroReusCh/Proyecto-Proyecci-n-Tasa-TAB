import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import time

# Desactivar warnings de tensorflow por consola
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import Callback

class TimeoutCallback(Callback):
    def __init__(self, timeout):
        super().__init__()
        self.timeout = timeout
        self.start_time = None

    def on_train_begin(self, logs=None):
        self.start_time = time.time()

    def on_batch_end(self, batch, logs=None):
        if self.timeout is not None and (time.time() - self.start_time) > self.timeout:
            self.model.stop_training = True
            print(f"\n[Timeout] Entrenamiento Keras detenido después de {self.timeout}s")

def _create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)

def train_lstm_keras(df_train: pd.DataFrame, df_test: pd.DataFrame, target_col: str = 'Tasa_TAB', seq_length: int = 14, timeout: int = None) -> dict:
    """
    Entrena un modelo LSTM puro utilizando Keras.
    """
    try:
        # Se necesita escalar los datos para redes neuronales
        scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Entrenamos el scaler solo con test para evitar Data Leakage
        train_data = df_train[[target_col]].values
        scaled_train = scaler.fit_transform(train_data)
        
        # Preparar data concatenando un poco de train para la primera prediccion de test
        full_data = pd.concat([df_train[[target_col]], df_test[[target_col]]]).values
        inputs = full_data[len(full_data) - len(df_test) - seq_length:]
        scaled_inputs = scaler.transform(inputs)
        
        # Secuencias de train
        X_train, y_train = _create_sequences(scaled_train, seq_length)
        # Secuencias de test
        X_test, y_test = _create_sequences(scaled_inputs, seq_length)
        
        # Arquitectura Keras
        model = Sequential([
            Input(shape=(seq_length, 1)),
            LSTM(50, activation='tanh', return_sequences=True),
            Dropout(0.2),
            LSTM(50, activation='tanh'),
            Dropout(0.2),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        callbacks = [TimeoutCallback(timeout)] if timeout else []
        
        # Entrenamiento (pocas épocas y batch ajustado para rapidez del prototipo local)
        model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0, validation_split=0.1, callbacks=callbacks)
        
        forecast_scaled = model.predict(X_test, verbose=0)
        forecast = scaler.inverse_transform(forecast_scaled).flatten()
        
        actuals = df_test[target_col].values
        
        rmse = np.sqrt(mean_squared_error(actuals, forecast))
        mae = mean_absolute_error(actuals, forecast)
        
        return {
            'model_name': 'LSTM (Keras)',
            'rmse': float(rmse),
            'mae': float(mae),
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'LSTM (Keras)', 'error': str(e)}

import logging
from typing import Optional
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Suppress PyTorch Lightning and NeuralForecast warnings globally
warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_lightning")
warnings.filterwarnings("ignore", category=UserWarning, module="neuralforecast")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pytorch_lightning")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS


def train_nbeats(
    df_train: pd.DataFrame,
    df_test: Optional[pd.DataFrame] = None,
    target_col: str = 'Tasa_TAB',
    horizon: Optional[int] = None,
) -> dict:
    """
    Entrena la arquitectura N-BEATS usando índice ordinal entero (freq=1)
    para mantener correspondencia 1-a-1 en días hábiles bancarios sin huecos de fin de semana.
    """
    try:
        if df_train is None or len(df_train) == 0:
            raise ValueError("El DataFrame de entrenamiento está vacío.")
        if target_col not in df_train.columns:
            raise KeyError(f"Columna objetivo '{target_col}' no encontrada en df_train.")

        y_train = np.asarray(df_train[target_col], dtype=float)
        if not np.isfinite(y_train).all():
            raise ValueError("df_train contiene valores no finitos en la columna objetivo.")

        if df_test is not None:
            h = len(df_test)
            if h <= 0:
                raise ValueError("El DataFrame de testeo está vacío.")
            if target_col not in df_test.columns:
                raise KeyError(f"Columna objetivo '{target_col}' no encontrada en df_test.")
            actuals = np.asarray(df_test[target_col], dtype=float)
        else:
            if horizon is None or int(horizon) <= 0:
                raise ValueError("Se requiere df_test o un horizon entero positivo.")
            h = int(horizon)
            actuals = None

        # Índice ordinal hábil 1-a-1 requerido por NeuralForecast con freq=1
        train_nf = pd.DataFrame({
            'unique_id': 'TAB_Serie',
            'ds': np.arange(len(df_train), dtype=int),
            'y': y_train,
        })

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Limitar el input_size dinámicamente para no exceder la longitud del train histórico
            input_size = int(max(14, min(2 * h, len(df_train) // 3)))

            models = [
                NBEATS(
                    h=h,
                    input_size=input_size,
                    max_steps=50,
                    scaler_type='standard',
                    enable_progress_bar=False,
                    logger=False,
                    enable_checkpointing=False,
                )
            ]

            nf = NeuralForecast(models=models, freq=1)

            # Entrenar modelo
            nf.fit(df=train_nf)

            # Predecir futuro ciego
            forecast_df = nf.predict()

        # Extraer forecast puro
        forecast = np.asarray(forecast_df['NBEATS'].values, dtype=float)

        if actuals is None:
            return {
                'model_name': 'N-BEATS (NeuralForecast)',
                'rmse': None,
                'mae': None,
                'forecast': forecast.tolist(),
            }

        rmse = float(np.sqrt(mean_squared_error(actuals, forecast)))
        mae = float(mean_absolute_error(actuals, forecast))

        return {
            'model_name': 'N-BEATS (NeuralForecast)',
            'rmse': rmse,
            'mae': mae,
            'forecast': forecast.tolist(),
        }

    except Exception as e:
        return {'model_name': 'N-BEATS (NeuralForecast)', 'error': str(e)}

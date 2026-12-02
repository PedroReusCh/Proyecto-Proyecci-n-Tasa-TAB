import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import logging
import warnings

# Suppress PyTorch Lightning and NeuralForecast warnings globally
warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_lightning")
warnings.filterwarnings("ignore", category=UserWarning, module="neuralforecast")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pytorch_lightning")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS

def train_nbeats(df_train: pd.DataFrame, df_test: pd.DataFrame, target_col: str = 'Tasa_TAB') -> dict:
    """
    Entrena la potentísima arquitectura N-BEATS nativa elaborada por ElementAI.
    NeuralForecast requiere un datastrut global con 'unique_id', 'ds', 'y'.
    """
    try:
        # Preparamos el dataset según las severas obligaciones de NeuralForecast
        train_nf = df_train[[target_col]].copy()
        train_nf.reset_index(inplace=True)
        train_nf.columns = ['ds', 'y']
        train_nf['unique_id'] = 'TAB_Serie'
        
        # La capacidad proyectiva equivale exactamente a la ventana test que queremos medir
        h = len(df_test)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Configurar modelo con arquitecturas genericas buenas pero sin reventar la RAM/CPU local
            # Limitar el input_size dinámicamente para no exceder la longitud del train histórico
            input_size = int(max(14, min(2 * h, len(df_train) // 3)))
            
            models = [
                NBEATS(
                    h=h, 
                    input_size=input_size, 
                    max_steps=50,     
                    scaler_type='standard',
                    enable_progress_bar=False
                )
            ]
            
            nf = NeuralForecast(models=models, freq='D')
            
            # Entrenar modelo
            nf.fit(df=train_nf)
            
            # Predecir futuro ciego
            forecast_df = nf.predict()
        
        # Extraer forecast puro
        forecast = forecast_df['NBEATS'].values
        actuals = df_test[target_col].values
        
        rmse = np.sqrt(mean_squared_error(actuals, forecast))
        mae = mean_absolute_error(actuals, forecast)
        
        return {
            'model_name': 'N-BEATS (NeuralForecast)',
            'rmse': float(rmse),
            'mae': float(mae),
            'forecast': forecast.tolist()
        }
        
    except Exception as e:
        return {'model_name': 'N-BEATS (NeuralForecast)', 'error': str(e)}

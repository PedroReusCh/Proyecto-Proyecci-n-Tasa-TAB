import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def train_prophet(df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
    """
    Entrena modelo Prophet de Meta (Facebook). 
    Espera DataFrames con el índice como fecha.
    """
    try:
        # Prophet requiere renombrar a 'ds' y 'y'
        p_train = df_train[['Tasa_TAB']].reset_index()
        p_train.columns = ['ds', 'y']
        
        p_test = df_test[['Tasa_TAB']].reset_index()
        p_test.columns = ['ds', 'y']
        
        # Opcional: Si hubieran exógenas en df_train, se agregarían como regresores. Para el MVP usamos univariado básico.
        m = Prophet(daily_seasonality=False, yearly_seasonality=True)
        m.fit(p_train)
        
        future = m.make_future_dataframe(periods=len(p_test))
        forecast_full = m.predict(future)
        
        # Extraer solo la proyección de los dias del test
        forecast = forecast_full.iloc[-len(p_test):]['yhat'].values
        
        rmse = np.sqrt(mean_squared_error(p_test['y'], forecast))
        mae = mean_absolute_error(p_test['y'], forecast)
        
        return {
            'model_name': 'Prophet',
            'rmse': rmse,
            'mae': mae,
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'Prophet', 'error': str(e)}

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import warnings

def train_arima(train_series: pd.Series, test_series: pd.Series, order=(5, 1, 0)) -> dict:
    """Entrena modelo ARIMA y calcula métricas en el test set."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(train_series, order=order)
            fitted = model.fit()
            forecast = fitted.forecast(steps=len(test_series))
        
        rmse = np.sqrt(mean_squared_error(test_series, forecast))
        mae = mean_absolute_error(test_series, forecast)
        
        return {
            'model_name': 'ARIMA',
            'rmse': rmse,
            'mae': mae,
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'ARIMA', 'error': str(e)}

def train_holt_winters(train_series: pd.Series, test_series: pd.Series) -> dict:
    """Entrena suavizado exponencial de Holt-Winters."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Usamos aditivo asumiendo que la tasa fluctua entorno a la tendencia sin varianza exponencial pura
            model = ExponentialSmoothing(train_series, trend='add', seasonal=None, initialization_method="estimated")
            fitted = model.fit()
            forecast = fitted.forecast(len(test_series))
        
        rmse = np.sqrt(mean_squared_error(test_series, forecast))
        mae = mean_absolute_error(test_series, forecast)
        
        return {
            'model_name': 'Holt-Winters',
            'rmse': rmse,
            'mae': mae,
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'Holt-Winters', 'error': str(e)}

def train_theta(train_series: pd.Series, test_series: pd.Series) -> dict:
    """Entrena modelo Theta Method clsico para series temporales de alto rendimiento."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # ThetaModel requiere indices con frecuencia establecida en Statsmodels.
            # Rellenamos de forma segura si viene sin frecuencia para evitar errores.
            if train_series.index.freq is None:
                train_series = train_series.asfreq('D', method='ffill')
                
            model = ThetaModel(train_series)
            fitted = model.fit()
            forecast = fitted.forecast(len(test_series))
            
        rmse = np.sqrt(mean_squared_error(test_series, forecast))
        mae = mean_absolute_error(test_series, forecast)
        
        return {
            'model_name': 'Theta Method',
            'rmse': float(rmse),
            'mae': float(mae),
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'Theta Method', 'error': str(e)}


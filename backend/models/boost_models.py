import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import optuna
import logging
import warnings

# Apagar logs innecesarios de optuna para no ensuciar la consola
optuna.logging.set_verbosity(optuna.logging.WARNING)

def _optimize_xgboost(X_train, y_train, X_val, y_val, n_trials=10, timeout=None):
    """Busca el hiper-parametro optimo para XGBoost."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': 42
        }
        
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        preds = model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        return mae
        
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study.best_params

def train_xgboost(df_train: pd.DataFrame, df_test: pd.DataFrame, target_col: str = 'Tasa_TAB', timeout: int = None) -> dict:
    try:
        # Hacer un mini-split de validacion del train para Optuna (ultimos 15 dias del set de prueba)
        val_size = 15
        train_sub = df_train.iloc[:-val_size]
        val_sub = df_train.iloc[-val_size:]
        
        X_t = train_sub.drop(columns=[target_col]).values
        y_t = train_sub[target_col].values
        X_v = val_sub.drop(columns=[target_col]).values
        y_v = val_sub[target_col].values
        
        best_params = _optimize_xgboost(X_t, y_t, X_v, y_v, n_trials=10, timeout=timeout)
        print(f" [Optuna XGBoost] Mejores pars encontrados: {best_params}")
        
        # Re-entrenar con todos los datos y los parametros ideales
        X_train_full = df_train.drop(columns=[target_col]).values
        y_train_full = df_train[target_col].values
        
        X_test = df_test.drop(columns=[target_col]).values
        y_test = df_test[target_col].values
        
        final_model = xgb.XGBRegressor(**best_params, random_state=42)
        final_model.fit(X_train_full, y_train_full)
        
        forecast = final_model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, forecast))
        mae = mean_absolute_error(y_test, forecast)
        
        return {
            'model_name': 'XGBoost (Optuna)',
            'rmse': float(rmse),
            'mae': float(mae),
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'XGBoost (Optuna)', 'error': str(e)}

def _optimize_lightgbm(X_train, y_train, X_val, y_val, n_trials=10, timeout=None):
    """Busca el hiper-parametro optimo para LightGBM."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'random_state': 42,
            'verbose': -1
        }
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
            preds = model.predict(X_val)
            
        mae = mean_absolute_error(y_val, preds)
        return mae
        
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study.best_params

def train_lightgbm(df_train: pd.DataFrame, df_test: pd.DataFrame, target_col: str = 'Tasa_TAB', timeout: int = None) -> dict:
    try:
        val_size = 15
        train_sub = df_train.iloc[:-val_size]
        val_sub = df_train.iloc[-val_size:]
        
        X_t = train_sub.drop(columns=[target_col]).values
        y_t = train_sub[target_col].values
        X_v = val_sub.drop(columns=[target_col]).values
        y_v = val_sub[target_col].values
        
        best_params = _optimize_lightgbm(X_t, y_t, X_v, y_v, n_trials=10, timeout=timeout)
        print(f" [Optuna LightGBM] Mejores pars encontrados: {best_params}")
        
        X_train_full = df_train.drop(columns=[target_col]).values
        y_train_full = df_train[target_col].values
        
        X_test = df_test.drop(columns=[target_col]).values
        y_test = df_test[target_col].values
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # El parámetro verbose es critico para no ver warnings infinitos
            final_model = lgb.LGBMRegressor(**best_params, random_state=42, verbose=-1)
            final_model.fit(X_train_full, y_train_full)
            forecast = final_model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, forecast))
        mae = mean_absolute_error(y_test, forecast)
        
        return {
            'model_name': 'LightGBM (Optuna)',
            'rmse': float(rmse),
            'mae': float(mae),
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'LightGBM (Optuna)', 'error': str(e)}

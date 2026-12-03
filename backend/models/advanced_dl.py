from datetime import timedelta
import inspect
import logging
import os
from pathlib import Path
import tempfile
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


def _get_lightning_root_dir() -> str:
    """Retorna un directorio temporal/runtime aislado para Lightning/NeuralForecast."""
    runtime_env = (os.environ.get("TAB_RUNTIME_DIR") or "").strip()
    target = Path(runtime_env) / "lightning_logs" if runtime_env else Path(tempfile.gettempdir()) / "tab_lightning_logs"
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def train_nbeats(
    df_train: pd.DataFrame,
    df_test: Optional[pd.DataFrame] = None,
    target_col: str = "Tasa_TAB",
    horizon: Optional[int] = None,
    timeout: Optional[float] = None,
    seed: int = 42,
) -> dict:
    """
    Entrena la arquitectura N-BEATS usando índice ordinal entero (freq=1),
    scaler_type='robust', max_steps=200, random_seed reproducible y early stopping
    cuando el tamaño muestral permite reservar val_size >= h.
    """
    try:
        if df_train is None or len(df_train) == 0:
            raise ValueError("El DataFrame de entrenamiento está vacío.")
        if target_col not in df_train.columns:
            raise KeyError(f"Columna objetivo '{target_col}' no encontrada en df_train.")
        if len(df_train) < 20:
            raise ValueError(
                f"Serie demasiado corta ({len(df_train)} filas) para entrenar N-BEATS."
            )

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
        train_nf = pd.DataFrame(
            {
                "unique_id": "TAB_Serie",
                "ds": np.arange(len(df_train), dtype=int),
                "y": y_train,
            }
        )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            input_size = int(max(14, min(2 * h, len(df_train) // 3)))
            max_steps = 200
            can_validate = len(df_train) >= input_size + 2 * h + 1
            val_size = h if can_validate else 0

            nbeats_kwargs = {
                "h": h,
                "input_size": input_size,
                "max_steps": max_steps,
                "scaler_type": "robust",
                "random_seed": int(seed),
                "enable_progress_bar": False,
                "logger": False,
                "enable_checkpointing": False,
                "default_root_dir": _get_lightning_root_dir(),
            }
            try:
                import torch

                torch.manual_seed(int(seed))
            except Exception:
                pass
            if timeout is not None and float(timeout) > 0:
                try:
                    import pytorch_lightning as pl

                    nbeats_kwargs["callbacks"] = [
                        pl.callbacks.Timer(duration=timedelta(seconds=float(timeout)))
                    ]
                except Exception:
                    pass
            if can_validate:
                nbeats_kwargs["early_stop_patience_steps"] = 5
                nbeats_kwargs["val_check_steps"] = 20

            models = [NBEATS(**nbeats_kwargs)]
            nf = NeuralForecast(models=models, freq=1)

            fit_params = inspect.signature(nf.fit).parameters
            accepts_val_size = "val_size" in fit_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in fit_params.values()
            )
            if val_size > 0 and accepts_val_size:
                nf.fit(df=train_nf, val_size=val_size)
            else:
                nf.fit(df=train_nf)

            forecast_df = nf.predict()

        conv_warnings = [
            f"{getattr(w.category, '__name__', str(w.category))}: {w.message}"
            for w in caught_warnings
            if "ConvergenceWarning" in getattr(w.category, "__name__", "")
            or "converg" in str(w.message).lower()
        ][:5]

        forecast = np.asarray(forecast_df["NBEATS"].values, dtype=float)
        params_out = {
            "h": h,
            "input_size": input_size,
            "max_steps": max_steps,
            "scaler_type": "robust",
            "random_seed": int(seed),
            "val_size": val_size,
        }
        if can_validate:
            params_out["early_stop_patience_steps"] = 5

        if actuals is None:
            return {
                "model_name": "N-BEATS (NeuralForecast)",
                "rmse": None,
                "mae": None,
                "forecast": forecast.tolist(),
                "params": params_out,
                "feature_importances": {},
                "warnings": conv_warnings,
            }

        rmse = float(np.sqrt(mean_squared_error(actuals, forecast)))
        mae = float(mean_absolute_error(actuals, forecast))

        return {
            "model_name": "N-BEATS (NeuralForecast)",
            "rmse": rmse,
            "mae": mae,
            "forecast": forecast.tolist(),
            "params": params_out,
            "feature_importances": {},
            "warnings": conv_warnings,
        }

    except Exception as e:
        return {"model_name": "N-BEATS (NeuralForecast)", "error": str(e)}

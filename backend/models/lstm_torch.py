import copy
import logging
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from backend.utils.reproducibility import create_torch_generator

logger = logging.getLogger(__name__)


class PyTorchLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1):
        super(PyTorchLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        dropout_rate = 0.2 if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, batch_first=True, dropout=dropout_rate
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


def _build_mimo_sequences(y: np.ndarray, seq_length: int, horizon: int):
    """
    Construye ventanas MIMO causales (X_i, Y_i) sobre diferencias de primer orden:
    - X_i: diferencias [t - seq_length + 1 .. t] de Tasa_TAB escaladas con RobustScaler
    - Y_i: desplazamientos acumulados [y_{t+1} - y_t, ..., y_{t+h} - y_t]
    """
    diffs = np.diff(y)
    n = len(y)
    n_windows = n - seq_length - horizon
    if n_windows < 1:
        raise ValueError(
            f"Serie insuficiente ({n} filas) para seq_length={seq_length} y horizon={horizon}."
        )

    n_val = max(1, int(n_windows * 0.1)) if n_windows >= 10 else 0
    n_train = n_windows - n_val

    # Escalar estrictamente sobre train_sub sin filtrar validación interna
    train_diff_end = seq_length + n_train - 1
    x_scaler = RobustScaler()
    x_scaler.fit(diffs[:train_diff_end].reshape(-1, 1))
    scaled_diffs = x_scaler.transform(diffs.reshape(-1, 1)).flatten()

    X_all, Y_all = [], []
    for t in range(seq_length, n - horizon):
        X_all.append(scaled_diffs[t - seq_length : t].reshape(seq_length, 1))
        Y_all.append(y[t + 1 : t + 1 + horizon] - y[t])

    X_arr = np.asarray(X_all, dtype=np.float32)
    Y_arr = np.asarray(Y_all, dtype=np.float32)

    X_train_sub = X_arr[:n_train]
    Y_train_sub = Y_arr[:n_train]
    y_scaler = RobustScaler()
    Y_train_scaled = y_scaler.fit_transform(Y_train_sub).astype(np.float32)
    # Alias compatible con pruebas que inspeccionan atributo de tendencia central del scaler
    y_scaler.mean_ = y_scaler.center_

    if n_val > 0:
        X_val_sub = X_arr[n_train:]
        Y_val_scaled = y_scaler.transform(Y_arr[n_train:]).astype(np.float32)
    else:
        X_val_sub, Y_val_scaled = None, None

    last_window = scaled_diffs[-seq_length:].reshape(1, seq_length, 1).astype(np.float32)
    return X_train_sub, Y_train_scaled, X_val_sub, Y_val_scaled, last_window, y_scaler


def train_lstm_torch(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame = None,
    target_col: str = "Tasa_TAB",
    seq_length: int = 14,
    horizon: int = None,
    timeout: int = None,
    seed: int = 42,
) -> dict:
    """
    Entrena un modelo LSTM MIMO directo utilizando PyTorch sin fuga de datos desde df_test.
    """
    try:
        if df_train is None or df_train.empty or target_col not in df_train.columns:
            raise ValueError("df_train inválido o sin columna objetivo.")

        h = len(df_test) if df_test is not None else horizon
        if h is None or int(h) <= 0:
            raise ValueError("El horizonte debe ser un entero positivo.")
        h = int(h)

        if len(df_train) < max(seq_length + 2, 20):
            raise ValueError(
                f"Serie demasiado corta ({len(df_train)} filas) para entrenar LSTM (PyTorch)."
            )

        y = df_train[target_col].to_numpy(dtype=float)
        if not np.all(np.isfinite(y)):
            raise ValueError("La serie de entrenamiento contiene valores no finitos.")

        X_train, Y_train_scaled, X_val, Y_val_scaled, last_window, y_scaler = _build_mimo_sequences(
            y, seq_length=seq_length, horizon=h
        )

        torch.manual_seed(seed)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
        Y_train_t = torch.tensor(Y_train_scaled, dtype=torch.float32, device=device)
        last_window_t = torch.tensor(last_window, dtype=torch.float32, device=device)
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device) if X_val is not None else None
        Y_val_t = torch.tensor(Y_val_scaled, dtype=torch.float32, device=device) if Y_val_scaled is not None else None

        # Generador aislado torch.Generator para reproducibilidad en DataLoader
        generator: torch.Generator = create_torch_generator(seed)
        dataset = TensorDataset(X_train_t, Y_train_t)
        loader = DataLoader(dataset, batch_size=32, shuffle=True, generator=generator)

        model = PyTorchLSTM(input_size=1, hidden_size=50, num_layers=2, output_size=h).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        start_time = time.time()
        epochs = 30
        patience = 5
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0
        timeout_reached = False
        for _epoch in range(epochs):
            if timeout_reached:
                break
            model.train()
            for batch_x, batch_y in loader:
                if timeout is not None and (time.time() - start_time) > timeout:
                    logger.warning("Entrenamiento PyTorch detenido por timeout después de %ss", timeout)
                    timeout_reached = True
                    break

                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            if timeout_reached or X_val_t is None or Y_val_t is None:
                continue

            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(X_val_t), Y_val_t).item())
            if val_loss < best_val_loss - 1e-7:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Inferencia MIMO en una sola pasada con la última ventana de df_train (cero lectura de df_test)
        model.eval()
        with torch.no_grad():
            delta_scaled_t = model(last_window_t)

        delta_scaled = delta_scaled_t.cpu().numpy()
        delta_pred = y_scaler.inverse_transform(delta_scaled).flatten()
        forecast = float(y[-1]) + delta_pred

        rmse, mae = None, None
        if df_test is not None and target_col in df_test.columns:
            actuals = df_test[target_col].to_numpy(dtype=float)
            if len(actuals) == len(forecast) and np.all(np.isfinite(actuals)):
                rmse = float(np.sqrt(mean_squared_error(actuals, forecast)))
                mae = float(mean_absolute_error(actuals, forecast))

        return {
            "model_name": "LSTM (PyTorch)",
            "rmse": rmse,
            "mae": mae,
            "forecast": forecast.tolist(),
            "params": {
                "seq_length": int(seq_length),
                "hidden_size": 50,
                "num_layers": 2,
                "epochs": epochs,
                "learning_rate": 0.001,
                "scaler": "RobustScaler",
                "seed": int(seed),
            },
            "feature_importances": {},
        }
    except Exception as e:
        return {"model_name": "LSTM (PyTorch)", "error": str(e)}

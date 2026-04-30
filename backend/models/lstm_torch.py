import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import time

class PyTorchLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1):
        super(PyTorchLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        # Tomamos el último output
        out = self.fc(out[:, -1, :])
        return out

def _create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)

def train_lstm_torch(df_train: pd.DataFrame, df_test: pd.DataFrame, target_col: str = 'Tasa_TAB', seq_length: int = 14, timeout: int = None) -> dict:
    """
    Entrena un modelo LSTM puro utilizando PyTorch.
    """
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        train_data = df_train[[target_col]].values
        scaled_train = scaler.fit_transform(train_data)
        
        full_data = pd.concat([df_train[[target_col]], df_test[[target_col]]]).values
        inputs = full_data[len(full_data) - len(df_test) - seq_length:]
        scaled_inputs = scaler.transform(inputs)
        
        X_train, y_train = _create_sequences(scaled_train, seq_length)
        X_test, y_test = _create_sequences(scaled_inputs, seq_length)
        
        # Convertir a tensores
        X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        
        # DataLoader
        dataset = TensorDataset(X_train_t, y_train_t)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Instanciar Modelo
        model = PyTorchLSTM().to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        start_time = time.time()
        model.train()
        epochs = 10
        timeout_reached = False
        for epoch in range(epochs):
            if timeout_reached:
                break
            for batch_x, batch_y in loader:
                if timeout is not None and (time.time() - start_time) > timeout:
                    print(f"\n[Timeout] Entrenamiento PyTorch detenido después de {timeout}s")
                    timeout_reached = True
                    break
                    
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
        # Evaluar
        model.eval()
        with torch.no_grad():
            forecast_scaled_t = model(X_test_t)
            
        forecast_scaled = forecast_scaled_t.cpu().numpy()
        forecast = scaler.inverse_transform(forecast_scaled).flatten()
        
        actuals = df_test[target_col].values
        
        rmse = np.sqrt(mean_squared_error(actuals, forecast))
        mae = mean_absolute_error(actuals, forecast)
        
        return {
            'model_name': 'LSTM (PyTorch)',
            'rmse': float(rmse),
            'mae': float(mae),
            'forecast': forecast.tolist()
        }
    except Exception as e:
        return {'model_name': 'LSTM (PyTorch)', 'error': str(e)}

import pytest
import pandas as pd
import os
import requests
from pydantic import ValidationError
from backend.data.ingestion import get_tab_data
from backend.data.external_api import get_exogenous_data, fetch_indicator_year, build_exogenous_features
from backend.utils.schemas import TabRowSchema, ExogenousRowSchema

# Mocking CSV_PATH for testing
TEST_CSV_PATH = "test_tab_data.csv"

def create_test_csv(content, path=TEST_CSV_PATH):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

@pytest.fixture(autouse=True)
def cleanup():
    yield
    if os.path.exists(TEST_CSV_PATH):
        os.remove(TEST_CSV_PATH)

# --- Schemas Tests ---
def test_pydantic_validation_tab_success():
    valid_data = {"Fecha": "2026-04-30", "Tasa_TAB": 5.42}
    row = TabRowSchema(**valid_data)
    assert row.Tasa_TAB == 5.42

def test_pydantic_validation_tab_negative():
    invalid_data = {"Fecha": "2026-04-30", "Tasa_TAB": -1.0}
    with pytest.raises(ValidationError, match="La tasa TAB no puede ser negativa"):
        TabRowSchema(**invalid_data)

def test_pydantic_validation_exogenous_out_of_range():
    invalid_data = {"Fecha": "2026-04-30", "TPM": -101.0}
    with pytest.raises(ValidationError, match="Valor macroeconómico fuera de rango realista"):
        ExogenousRowSchema(**invalid_data)

# --- Ingestion Tests ---
def test_ingestion_success(monkeypatch):
    import backend.data.ingestion
    monkeypatch.setattr(backend.data.ingestion, "CSV_PATH", TEST_CSV_PATH)
    create_test_csv("Fecha;Tasa\n30-04-2026;5,42\n01-05-2026;5,45")
    
    df = get_tab_data()
    assert len(df) == 2
    assert df.iloc[0]['Tasa_TAB'] == 5.42

def test_ingestion_file_not_found(monkeypatch):
    import backend.data.ingestion
    monkeypatch.setattr(backend.data.ingestion, "CSV_PATH", "non_existent.csv")
    with pytest.raises(FileNotFoundError):
        get_tab_data()

def test_ingestion_with_invalid_csv(monkeypatch):
    import backend.data.ingestion
    monkeypatch.setattr(backend.data.ingestion, "CSV_PATH", TEST_CSV_PATH)
    
    # Caso 1: Columnas insuficientes
    create_test_csv("OnlyOneColumn\nValue1")
    with pytest.raises(ValueError, match="debe tener al menos 2 columnas"):
        get_tab_data()

    # Caso 2: Columnas correctas pero datos basura
    create_test_csv("Col1;Col2\nGarbage;Data")
    with pytest.raises(ValueError, match="No se encontraron datos válidos"):
        get_tab_data()

def test_ingestion_partial_failure(monkeypatch):
    import backend.data.ingestion
    monkeypatch.setattr(backend.data.ingestion, "CSV_PATH", TEST_CSV_PATH)
    
    # Fila 1: Válida
    # Fila 2: Válida para pandas pero inválida para Pydantic (tasa negativa)
    # Fila 3: Válida
    create_test_csv("Fecha;Tasa\n30-04-2026;5,42\n01-05-2026;-1,0\n02-05-2026;5,46")
    
    df = get_tab_data()
    assert len(df) == 2
    assert df.index[0] == pd.Timestamp("2026-04-30")
    assert df.index[1] == pd.Timestamp("2026-05-02")

# --- External API Tests ---
def test_fetch_indicator_year_success(monkeypatch):
    class MockResponse:
        def __init__(self):
            self.status_code = 200
        def json(self):
            return {'serie': [{'fecha': '2023-01-02T03:00:00.000Z', 'valor': 11.25}]}
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: MockResponse())
    import asyncio
    loop = asyncio.new_event_loop()
    res = loop.run_until_complete(fetch_indicator_year('tpm', 2023))
    loop.close()
    assert len(res) == 1

def test_fetch_indicator_year_non_200(monkeypatch):
    class MockResponse:
        def __init__(self):
            self.status_code = 404
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: MockResponse())
    import asyncio
    loop = asyncio.new_event_loop()
    res = loop.run_until_complete(fetch_indicator_year('tpm', 2023))
    loop.close()
    assert res == []

def test_fetch_indicator_year_error(monkeypatch):
    def mock_get(*args, **kwargs):
        raise Exception("Connection error")
    monkeypatch.setattr(requests, "get", mock_get)
    import asyncio
    loop = asyncio.new_event_loop()
    res = loop.run_until_complete(fetch_indicator_year('tpm', 2023))
    loop.close()
    assert res == []

def test_build_exogenous_features_with_garbage(monkeypatch):
    class MockResponse:
        def __init__(self):
            self.status_code = 200
        def json(self):
            return {'serie': [
                {'fecha': '2023-01-01T03:00:00.000Z', 'valor': 11.25},
                {'fecha': '2023-01-02T03:00:00.000Z', 'valor': -101.0}
            ]}
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: MockResponse())
    import asyncio
    loop = asyncio.new_event_loop()
    try:
        df = loop.run_until_complete(build_exogenous_features(2023, 2023))
        df_nolag = loop.run_until_complete(
            build_exogenous_features(2023, 2023, ipc_publication_lag_days=0)
        )
    finally:
        loop.close()
    # Verificar descarte de -101.0 (ni 2023-01-02 para TPM ni 2023-01-16 para IPC desplazado 14d)
    assert pd.Timestamp("2023-01-02") not in df.index
    assert pd.Timestamp("2023-01-16") not in df.index
    assert (df.dropna() != -101.0).all().all()
    assert df.loc[pd.Timestamp("2023-01-01"), "TPM"] == 11.25
    assert pd.isna(df.loc[pd.Timestamp("2023-01-01"), "IPC"])
    assert df.loc[pd.Timestamp("2023-01-15"), "IPC"] == 11.25
    assert len(df_nolag) == 1

def test_get_exogenous_data_empty(monkeypatch):
    class MockResponse:
        def __init__(self):
            self.status_code = 200
        def json(self):
            return {'serie': []}
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: MockResponse())
    df = get_exogenous_data(2023)
    assert df.empty

def test_get_exogenous_data_success(monkeypatch):
    class MockResponse:
        def __init__(self, indicator):
            self.status_code = 200
            self.indicator = indicator
        def json(self):
            if 'tpm' in self.indicator:
                return {'serie': [{'fecha': '2023-01-01T03:00:00.000Z', 'valor': 11.25}]}
            return {'serie': [{'fecha': '2023-01-01T03:00:00.000Z', 'valor': 3.0}]}
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: MockResponse(url))
    df = get_exogenous_data(2023)
    assert not df.empty
    assert 'TPM' in df.columns
    assert 'IPC' in df.columns

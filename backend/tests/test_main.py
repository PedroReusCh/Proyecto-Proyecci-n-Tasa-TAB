import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "AutoML Engine is running"}

def test_get_status():
    response = client.get("/api/automl/status")
    assert response.status_code == 200
    assert "status" in response.json()

def test_start_automl(monkeypatch):
    # Evitar ejecutar el pipeline real de forma síncrona en el test de endpoint
    monkeypatch.setattr("backend.main.execute_pipeline", lambda horizon: None)
    
    response = client.post("/api/automl/start")
    assert response.status_code == 200
    assert "Competencia AutoML" in response.json()["message"]
    assert "iniciada en segundo plano" in response.json()["message"]
    
    # Intentar correr de nuevo mientras el status es "running"
    # Esto es un poco mock, el estado ya es 'running' por la request anterior
    from backend.main import LATEST_RESULTS
    LATEST_RESULTS["status"] = "running"
    
    response2 = client.post("/api/automl/start")
    assert response2.status_code == 200
    assert "esta en curso" in response2.json()["message"]
    
    # Restaurar
    LATEST_RESULTS["status"] = "idle"

def test_get_history(monkeypatch):
    def mock_get_history():
        return [{"model_name": "TestModel", "metrics": {"mae": 0.1}}]
    monkeypatch.setattr("backend.main.get_tournament_history", mock_get_history)
    
    response = client.get("/api/automl/history")
    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["model_name"] == "TestModel"

def test_execute_pipeline_success(monkeypatch):
    from backend.main import execute_pipeline, LATEST_RESULTS
    
    def mock_get_tab_data():
        import pandas as pd
        return pd.DataFrame({"Tasa_TAB": [1.0] * 1100})
        
    def mock_get_exogenous_data(start_year):
        import pandas as pd
        return pd.DataFrame({"TPM": [1.0] * 1100})
        
    def mock_run_eda(df, df_exo):
        return {"report": "ok"}
        
    def mock_build_features(df, df_exo):
        return df
        
    def mock_run_automl(df, **kwargs):
        return {"winner": "Test", "winner_metrics": {"mae": 0.1}}
        
    monkeypatch.setattr("backend.main.get_tab_data", mock_get_tab_data)
    monkeypatch.setattr("backend.main.get_exogenous_data", mock_get_exogenous_data)
    monkeypatch.setattr("backend.main.run_eda", mock_run_eda)
    monkeypatch.setattr("backend.main.build_features", mock_build_features)
    monkeypatch.setattr("backend.main.run_automl_tournament", mock_run_automl)
    
    execute_pipeline(30)
    assert LATEST_RESULTS["status"] == "completed"
    assert LATEST_RESULTS["automl"]["winner"] == "Test"

def test_execute_pipeline_error(monkeypatch):
    from backend.main import execute_pipeline, LATEST_RESULTS
    
    def mock_get_tab_data():
        raise ValueError("Simulated pipeline error")
        
    monkeypatch.setattr("backend.main.get_tab_data", mock_get_tab_data)
    
    execute_pipeline(30)
    assert LATEST_RESULTS["status"] == "error"
    assert any("Simulated pipeline error" in log for log in LATEST_RESULTS["logs"])
    
    LATEST_RESULTS["status"] = "idle"

def test_get_status_with_horizon(monkeypatch):
    from backend.main import LATEST_RESULTS
    
    # 1. Mockear la firma base para tener control total
    monkeypatch.setattr("backend.main.get_data_signature_base", lambda: "test_signature_base")
    
    # 2. Mockear la carga del caché de disco
    dummy_cache = {
        "180": {
            "cache_signature": "test_signature_base_180",
            "eda": {"report": "ok_from_cache"},
            "automl": {"winner": "TestModelFromCache", "winner_metrics": {"mae": 0.05}},
            "logs": ["Log de cache 180"]
        }
    }
    monkeypatch.setattr("backend.main.load_results_cache", lambda: dummy_cache)
    
    # 3. Consultar un horizonte que SI está en la caché (180)
    response = client.get("/api/automl/status?horizon=180")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["eda"] == {"report": "ok_from_cache"}
    assert data["automl"]["winner"] == "TestModelFromCache"
    assert "Log de cache 180" in data["logs"]
    assert data["cache_signature"] == "test_signature_base_180"
    
    # 4. Consultar un horizonte que NO está en la caché (90) -> Debe retornar idle y limpiar/resetear
    response_missing = client.get("/api/automl/status?horizon=90")
    assert response_missing.status_code == 200
    data_missing = response_missing.json()
    assert data_missing["status"] == "idle"
    assert data_missing["automl"] is None
    assert data_missing["eda"] is None
    
    # Restaurar estado por defecto
    LATEST_RESULTS["status"] = "idle"
    LATEST_RESULTS["eda"] = None
    LATEST_RESULTS["automl"] = None
    LATEST_RESULTS["logs"] = []
    LATEST_RESULTS["cache_signature"] = None


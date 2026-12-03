import json
import math
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.main import app, state_manager
from backend.utils.schemas import ExogenousRowSchema, TabRowSchema


@pytest.fixture
def client():
    return TestClient(app)


# ============================================================================
# BE-05: CORS estricto, manejo seguro de errores (error_id) y X-API-Key opcional
# ============================================================================


def test_be05_cors_rechaza_origen_malicioso_y_acepta_localhost(client):
    """Origin https://evil.com no debe recibir Access-Control-Allow-Origin; http://localhost:5173 sí."""
    res_evil = client.get("/", headers={"Origin": "https://evil.com"})
    assert res_evil.status_code == 200
    assert res_evil.headers.get("access-control-allow-origin") != "https://evil.com"
    assert res_evil.headers.get("access-control-allow-origin") != "*"

    res_ok = client.get("/", headers={"Origin": "http://localhost:5173"})
    assert res_ok.status_code == 200
    assert res_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_be05_error_interno_retorna_500_con_error_id_sin_filtrar_rutas(client, monkeypatch):
    """Un fallo interno inesperado debe retornar HTTP 500 con error_id sin exponer str(e), stacktrace ni rutas."""
    secret_path = r"C:\Users\preusc\Downloads\secreto_interno.xlsx"

    def boom_sync():
        raise RuntimeError(f"Fallo crítico leyendo {secret_path} en línea 99")

    monkeypatch.setattr("backend.main.sync_cbf_historical_data_from_web", boom_sync)

    res = client.post("/api/data/sync-cbf-web")
    assert res.status_code == 500
    body = res.json()
    body_text = json.dumps(body, ensure_ascii=False)
    assert "error_id" in body
    assert body["error_id"]
    assert "C:\\Users\\preusc\\Downloads" not in body_text
    assert "secreto_interno" not in body_text
    assert "Fallo crítico" not in body_text
    assert "Traceback" not in body_text

    # Verificar también en append-manual que errores inesperados no filtran rutas ni str(e)
    def boom_append(_df):
        raise RuntimeError(f"Error de disco en {secret_path}")

    monkeypatch.setattr("backend.main.append_and_deduplicate", boom_append)
    res_manual = client.post(
        "/api/data/append-manual",
        json={"fecha": "19-05-2026", "tasa_tab": 5.42},
    )
    assert res_manual.status_code == 500
    manual_body = res_manual.json()
    manual_text = json.dumps(manual_body, ensure_ascii=False)
    assert "error_id" in manual_body
    assert "preusc" not in manual_text
    assert "Error de disco" not in manual_text


def test_be05_import_cbf_404_no_expone_ruta_personal(client, monkeypatch):
    """HTTP 404 en /api/data/import-cbf-excel no debe exponer rutas absolutas personales."""
    monkeypatch.setattr("backend.main.check_and_import_local_downloads", lambda: (None, 0))
    res = client.post("/api/data/import-cbf-excel")
    assert res.status_code == 404
    detail = res.json().get("detail", "")
    assert "C:\\Users\\preusc" not in detail
    assert "preusc" not in detail


def test_be05_api_key_opcional_desactivada_y_activa(client, tmp_path, monkeypatch):
    """
    Sin TAB_API_KEY, los POST funcionan sin X-API-Key.
    Con TAB_API_KEY configurada, POST sin header -> 401, inválida -> 403, válida -> 200,
    y los GET permanecen accesibles sin clave.
    """
    state_manager.reset_idle()
    monkeypatch.setattr("backend.main.execute_pipeline", lambda horizon: None)

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    # 1. Sin TAB_API_KEY configurada -> POST funcionan normalmente
    monkeypatch.delenv("TAB_API_KEY", raising=False)
    res_no_key = client.post("/api/automl/start?horizon=30")
    assert res_no_key.status_code == 200
    state_manager.reset_idle()

    res_manual_no_key = client.post(
        "/api/data/append-manual",
        json={"fecha": "19-05-2026", "tasa_tab": 5.40},
    )
    assert res_manual_no_key.status_code == 200
    state_manager.reset_idle()

    # 2. Con TAB_API_KEY configurada
    monkeypatch.setenv("TAB_API_KEY", "clave-super-secreta-123")

    # Sin cabecera -> 401
    for path, kwargs in [
        ("/api/automl/start", {}),
        ("/api/data/append-manual", {"json": {"fecha": "20-05-2026", "tasa_tab": 5.41}}),
        ("/api/data/import-cbf-excel", {}),
        ("/api/data/sync-cbf-web", {}),
        ("/api/data/upload-file", {"files": {"file": ("t.csv", b"Fecha;Tasa_TAB\n20-05-2026;5,41\n", "text/csv")}}),
    ]:
        r_missing = client.post(path, **kwargs)
        assert r_missing.status_code == 401, f"Esperado 401 en {path}, recibido {r_missing.status_code}"

    # Clave incorrecta -> 403
    r_bad = client.post("/api/automl/start", headers={"X-API-Key": "clave-incorrecta"})
    assert r_bad.status_code == 403

    r_bad_manual = client.post(
        "/api/data/append-manual",
        headers={"X-API-Key": "clave-incorrecta"},
        json={"fecha": "20-05-2026", "tasa_tab": 5.41},
    )
    assert r_bad_manual.status_code == 403

    # Clave válida -> 200
    r_good = client.post("/api/automl/start?horizon=30", headers={"X-API-Key": "clave-super-secreta-123"})
    assert r_good.status_code == 200
    assert r_good.json()["started"] is True
    state_manager.reset_idle()

    r_good_manual = client.post(
        "/api/data/append-manual",
        headers={"X-API-Key": "clave-super-secreta-123"},
        json={"fecha": "20-05-2026", "tasa_tab": 5.41},
    )
    assert r_good_manual.status_code == 200
    state_manager.reset_idle()

    # GET siguen accesibles sin X-API-Key
    monkeypatch.setattr("backend.main.get_tournament_history", lambda: [])
    assert client.get("/").status_code == 200
    assert client.get("/api/automl/status").status_code == 200
    assert client.get("/api/automl/history").status_code == 200


# ============================================================================
# BE-06: Schemas estrictos, horizon, response_model, CSV/EDA/Boost bordes
# ============================================================================


def test_be06_schemas_rechazan_nan_inf_y_rangos_invalidos():
    """TabRowSchema y ExogenousRowSchema deben rechazar NaN, Inf y valores fuera de rango conservando mensajes."""
    with pytest.raises(ValidationError, match="La tasa TAB no puede ser negativa"):
        TabRowSchema(Fecha="2026-05-01", Tasa_TAB=-0.5)

    for bad_val in (float("nan"), float("inf"), float("-inf"), 100.5):
        with pytest.raises(ValidationError):
            TabRowSchema(Fecha="2026-05-01", Tasa_TAB=bad_val)

    with pytest.raises(ValidationError, match="Valor macroeconómico fuera de rango realista"):
        ExogenousRowSchema(Fecha="2026-05-01", TPM=-101.0)

    for bad_exo in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            ExogenousRowSchema(Fecha="2026-05-01", TPM=bad_exo)
        with pytest.raises(ValidationError):
            ExogenousRowSchema(Fecha="2026-05-01", IPC=bad_exo)


def test_be06_manual_record_rechaza_tasa_negativa_nan_y_fecha_invalida(client, tmp_path, monkeypatch):
    """POST /api/data/append-manual debe retornar 422 ante tasa_tab=-1, >100, NaN o fecha inválida."""
    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))
    monkeypatch.delenv("TAB_API_KEY", raising=False)

    r_neg = client.post("/api/data/append-manual", json={"fecha": "19-05-2026", "tasa_tab": -1})
    assert r_neg.status_code == 422

    r_over = client.post("/api/data/append-manual", json={"fecha": "19-05-2026", "tasa_tab": 105.0})
    assert r_over.status_code == 422

    r_bad_date = client.post("/api/data/append-manual", json={"fecha": "2026-13-40", "tasa_tab": 5.0})
    assert r_bad_date.status_code == 422

    r_iso_date = client.post("/api/data/append-manual", json={"fecha": "2026-05-19", "tasa_tab": 5.0})
    assert r_iso_date.status_code == 422

    # NaN serializado en payload crudo JSON o validado directamente en ManualRecord
    from backend.main import ManualRecord

    with pytest.raises(ValidationError):
        ManualRecord(fecha="19-05-2026", tasa_tab=float("nan"))

    r_nan_raw = client.post(
        "/api/data/append-manual",
        content=b'{"fecha": "19-05-2026", "tasa_tab": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert r_nan_raw.status_code == 422


def test_be06_horizon_fuera_de_rango_retorna_422(client, monkeypatch):
    """/api/automl/start y /api/automl/status deben retornar 422 para horizon fuera de [7, 365]."""
    monkeypatch.delenv("TAB_API_KEY", raising=False)
    for invalid_h in (0, 6, 366, 10000):
        res_start = client.post(f"/api/automl/start?horizon={invalid_h}")
        assert res_start.status_code == 422, f"/start horizon={invalid_h} retornó {res_start.status_code}"

        res_status = client.get(f"/api/automl/status?horizon={invalid_h}")
        assert res_status.status_code == 422, f"/status horizon={invalid_h} retornó {res_status.status_code}"


def test_be06_endpoints_declaran_response_model():
    """Todos los endpoints principales deben declarar su response_model canónico."""
    expected_models = {
        ("/api/data/append-manual", "POST"): "IngestResponse",
        ("/api/data/upload-file", "POST"): "IngestResponse",
        ("/api/data/import-cbf-excel", "POST"): "IngestResponse",
        ("/api/data/sync-cbf-web", "POST"): "SyncWebResponse",
        ("/api/automl/start", "POST"): "StartResponse",
        ("/api/automl/status", "GET"): "StatusResponse",
        ("/api/automl/history", "GET"): "list[HistoryEntry]",
        ("/", "GET"): "RootResponse",
    }

    found = {}
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", set()) or set()
        for method in methods:
            if (path, method) in expected_models:
                rm = getattr(route, "response_model", None)
                found[(path, method)] = rm

    for key, expected_name in expected_models.items():
        rm = found.get(key)
        assert rm is not None, f"Falta response_model en {key}"
        if expected_name == "list[HistoryEntry]":
            assert "HistoryEntry" in repr(rm)
        else:
            assert rm.__name__ == expected_name


def test_be06_append_and_deduplicate_rechaza_invalidas_y_get_tab_data_deduplica(tmp_path, monkeypatch):
    """append_and_deduplicate no debe escribir tasas negativas en CSV; get_tab_data debe retornar índice único."""
    from backend.data.ingestion import get_tab_data
    from backend.data.ingestion_manager import append_and_deduplicate

    csv_master = tmp_path / "master.csv"
    csv_master.write_text(
        "Fecha;Tasa_TAB\n18-05-2026;5,35\n18-05-2026;5,40\n19-05-2026;5,42\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    # get_tab_data debe deduplicar índice conservando el último registro
    df_read = get_tab_data()
    assert df_read.index.is_unique
    assert len(df_read) == 2
    assert float(df_read.loc[pd.Timestamp("2026-05-18"), "Tasa_TAB"]) == 5.40

    # append_and_deduplicate con filas negativas y NaN no debe ensuciar el CSV
    bad_df = pd.DataFrame([
        {"Fecha": "2026-05-20", "Tasa_TAB": -3.5},
        {"Fecha": "2026-05-21", "Tasa_TAB": float("nan")},
        {"Fecha": "2026-05-22", "Tasa_TAB": 120.0},
    ])
    added = append_and_deduplicate(bad_df)
    assert added == 0
    content = csv_master.read_text(encoding="utf-8")
    assert "-3" not in content
    assert "20-05-2026" not in content
    assert "22-05-2026" not in content


def test_be06_run_eda_longitud_minima_y_json_estricto_con_tpm_constante():
    """run_eda debe manejar series cortas sin crash y convertir NaN/Inf de correlaciones a None."""
    from backend.eda.exploratory import run_eda

    # Serie muy corta (<= 35) -> error controlado sin excepción, JSON estricto válido
    short_dates = pd.date_range("2026-01-01", periods=10, freq="B")
    short_df = pd.DataFrame({"Tasa_TAB": np.linspace(5.0, 5.5, 10)}, index=short_dates)
    short_report = run_eda(short_df)
    assert isinstance(short_report, dict)
    assert "error" in short_report
    json.dumps(short_report, allow_nan=False)

    # Serie válida con TPM constante -> correlación NaN convertida a None
    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    rng = np.random.default_rng(42)
    y = np.linspace(4.5, 5.5, 60) + rng.normal(0, 0.05, 60)
    df_tab = pd.DataFrame({"Tasa_TAB": y}, index=dates)
    df_exo = pd.DataFrame({"TPM": np.full(60, 5.0), "IPC": y * 0.5}, index=dates)

    report = run_eda(df_tab, df_exo)
    assert report["exogenous_correlation"]["TPM"] is None
    assert math.isfinite(report["exogenous_correlation"]["IPC"])
    # Debe serializarse estrictamente sin NaN/Inf
    dumped = json.dumps(report, allow_nan=False)
    assert "NaN" not in dumped


def test_be06_boost_models_val_size_dinamico_y_serie_corta():
    """boost_models debe usar val_size = min(15, max(1, len(df_train)//5)) y fallar controlado con len < 20."""
    from backend.models.boost_models import (
        _prepare_direct_horizon_splits,
        train_catboost,
        train_elasticnet,
        train_lightgbm,
        train_xgboost,
    )

    dates_short = pd.date_range("2026-01-01", periods=10, freq="B")
    df_short = pd.DataFrame({"Tasa_TAB": np.linspace(5.0, 5.2, 10), "TPM": [5.0] * 10}, index=dates_short)
    df_test = pd.DataFrame({"Tasa_TAB": [5.3] * 5, "TPM": [5.0] * 5}, index=pd.date_range("2026-01-15", periods=5, freq="B"))

    for fn in (train_xgboost, train_lightgbm, train_catboost, train_elasticnet):
        res = fn(df_short, df_test, timeout=1)
        assert "error" in res

    # Verificar val_size dinámico para len(df_train) == 25 -> val_size == 5 -> len(train_sub) == 20
    dates_25 = pd.date_range("2026-01-01", periods=25, freq="B")
    df_25 = pd.DataFrame({"Tasa_TAB": np.linspace(5.0, 5.5, 25), "TPM": [5.0] * 25}, index=dates_25)
    splits = _prepare_direct_horizon_splits(df_25, df_test=None, target_col="Tasa_TAB", horizon=30)
    assert splits["X_v"].shape[0] > 0
    # Para len=25, val_size = min(15, max(1, 25 // 5)) = 5 => val_horizon = 5, X_cut = 5, X_int con len(val_sub)=5 (s=1..3 => 4+3+2=9) => 14 filas
    assert len(splits["X_v"]) == 14

    # Verificar tope val_size == 15 para len(df_train) == 100 -> train_sub == 85
    import backend.models.boost_models as bm

    observed_val_lens = []
    orig_build_val = bm._build_validation_pairs

    def spy_build_val(train_sub, val_sub, feature_cols, target_col, horizon):
        observed_val_lens.append((len(train_sub), len(val_sub)))
        return orig_build_val(train_sub, val_sub, feature_cols, target_col, horizon)

    df_100 = pd.DataFrame(
        {"Tasa_TAB": np.linspace(5.0, 6.0, 100), "TPM": [5.0] * 100},
        index=pd.date_range("2025-01-01", periods=100, freq="B"),
    )
    orig_attr = bm._build_validation_pairs
    bm._build_validation_pairs = spy_build_val
    try:
        bm._prepare_direct_horizon_splits(df_100, df_test=None, target_col="Tasa_TAB", horizon=30)
    finally:
        bm._build_validation_pairs = orig_attr
    assert observed_val_lens == [(85, 15)]


def test_be05_cors_env_var_y_archivos_despliegue(monkeypatch):
    """TAB_CORS_ORIGINS coma-separado, Dockerfile.backend e Iniciar_TAB_AutoML.bat cumplen contratos."""
    from pathlib import Path
    from backend.main import get_cors_origins

    monkeypatch.delenv("TAB_CORS_ORIGINS", raising=False)
    assert get_cors_origins() == ["http://localhost:5173", "http://127.0.0.1:5173"]

    monkeypatch.setenv("TAB_CORS_ORIGINS", "https://tab.ejemplo.cl, https://app.ejemplo.cl ")
    assert get_cors_origins() == ["https://tab.ejemplo.cl", "https://app.ejemplo.cl"]

    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "Dockerfile.backend").read_text(encoding="utf-8")
    assert "TAB_CORS_ORIGINS" in dockerfile

    bat_text = (repo_root / "Iniciar_TAB_AutoML.bat").read_text(encoding="utf-8")
    assert "TAB_CORS_ORIGINS" in bat_text


def test_be05_import_cbf_file_not_found_exception_sin_rutas(client, monkeypatch):
    """FileNotFoundError en /import-cbf-excel retorna 404 sin exponer rutas internas."""
    def raise_fnf():
        raise FileNotFoundError(r"C:\Users\preusc\Downloads\Tasas-TAB.xlsx")

    monkeypatch.setattr("backend.main.check_and_import_local_downloads", raise_fnf)
    res = client.post("/api/data/import-cbf-excel")
    assert res.status_code == 404
    assert "preusc" not in res.text
    assert r"C:\Users" not in res.text


def test_be06_append_and_deduplicate_reporta_discarded_rows_y_sin_interpolate(tmp_path, monkeypatch):
    """append_and_deduplicate reporta discarded_rows y get_tab_data no conserva .interpolate() muerto."""
    import inspect
    from backend.data.ingestion import get_tab_data
    from backend.data.ingestion_manager import append_and_deduplicate

    assert ".interpolate(" not in inspect.getsource(get_tab_data)

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    df_mix = pd.DataFrame([
        {"Fecha": "2026-05-19", "Tasa_TAB": 5.42},
        {"Fecha": "2026-05-20", "Tasa_TAB": -1.0},
        {"Fecha": "2026-05-21", "Tasa_TAB": float("nan")},
        {"Fecha": "2026-05-22", "Tasa_TAB": float("inf")},
    ])
    net_added, discarded_rows = append_and_deduplicate(df_mix, return_discarded=True)
    assert net_added == 1
    assert discarded_rows == 3

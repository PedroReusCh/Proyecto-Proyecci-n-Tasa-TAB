import json
import os
import shutil
import threading
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from backend.automl.orchestrator import run_automl_tournament
from backend.data import external_api, ingestion_manager
from backend.main import app, state_manager


# ============================================================================
# BE-07: Concurrencia en external_api, /status O(1) sin red y timeout global
# ============================================================================


def test_be07_external_api_concurrente_y_cache_ttl(monkeypatch):
    """
    8 peticiones simuladas de 0.5s cada una (4 años x 2 indicadores) deben completarse
    en < 1.5s mediante ThreadPoolExecutor(max_workers=4), y el caché TTL debe evitar
    llamadas repetidas hasta llamar a clear_exogenous_cache().
    """
    assert hasattr(external_api, "clear_exogenous_cache")
    external_api.clear_exogenous_cache()

    call_count = 0
    count_lock = threading.Lock()

    class MockResp:
        def __init__(self, url: str):
            self.status_code = 200
            self.url = url

        def json(self):
            year = self.url.rstrip("/").split("/")[-1]
            if "/tpm/" in self.url:
                return {"serie": [{"fecha": f"{year}-01-02T03:00:00.000Z", "valor": 5.0}]}
            return {"serie": [{"fecha": f"{year}-01-02T03:00:00.000Z", "valor": 0.4}]}

    def slow_get(url, **kwargs):
        nonlocal call_count
        assert kwargs.get("timeout", 0) <= 8
        with count_lock:
            call_count += 1
        time.sleep(0.5)
        return MockResp(url)

    monkeypatch.setattr(requests, "get", slow_get)
    current_year = datetime.now().year
    start_year = current_year - 3  # 4 años x 2 indicadores = 8 requests

    t0 = time.perf_counter()
    df1 = external_api.get_exogenous_data(start_year=start_year)
    elapsed = time.perf_counter() - t0

    assert not df1.empty
    assert call_count == 8
    assert elapsed < 1.5, f"Se esperaba ejecución concurrente < 1.5s, tardó {elapsed:.2f}s"

    # Segunda llamada dentro del TTL debe usar caché en memoria (0 llamadas HTTP adicionales)
    df2 = external_api.get_exogenous_data(start_year=start_year)
    assert call_count == 8
    assert df2.equals(df1)

    # Limpiar caché fuerza nueva consulta HTTP
    external_api.clear_exogenous_cache()
    df3 = external_api.get_exogenous_data(start_year=start_year)
    assert call_count == 16
    assert not df3.empty


def test_be07_status_sin_llamadas_externas_y_o1(monkeypatch):
    """
    GET /api/automl/status (con y sin ?horizon=) debe responder en O(1) ms
    con 0 llamadas HTTP salientes hacia mindicador.cl.
    """
    state_manager.reset_idle()
    external_calls = []

    def fail_external(*args, **kwargs):
        external_calls.append((args, kwargs))
        raise AssertionError("No debe invocar llamadas HTTP externas desde /api/automl/status")

    monkeypatch.setattr("backend.main.get_exogenous_data", fail_external)
    monkeypatch.setattr(requests, "get", fail_external)

    client = TestClient(app)

    t0 = time.perf_counter()
    res1 = client.get("/api/automl/status")
    res2 = client.get("/api/automl/status?horizon=30")
    elapsed = time.perf_counter() - t0

    assert res1.status_code == 200
    assert res2.status_code == 200
    assert external_calls == []
    assert elapsed < 0.5
    state_manager.reset_idle()


def test_be07_orchestrator_timeout_global_no_cuelga_por_modelo_bloqueado(monkeypatch, tmp_path):
    """
    Un modelo bloqueado con time.sleep(...) no debe colgar el torneo;
    el torneo finaliza acotado al vencer as_completed(..., timeout=...)
    devolviendo el resto de modelos y logueando advertencia.
    """
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    dates = pd.bdate_range("2024-01-01", periods=100)
    df = pd.DataFrame({"Tasa_TAB": np.linspace(4.0, 5.0, 100)}, index=dates)

    def _fast_mock(func_name: str, display_name: str):
        def _fn(*args, **kwargs):
            test_arg = args[1] if len(args) > 1 else kwargs.get("df_test", kwargs.get("test_series"))
            h = len(test_arg) if test_arg is not None else int(kwargs.get("horizon", 30))
            return {
                "model_name": display_name,
                "mae": None if test_arg is None else 0.05,
                "rmse": None if test_arg is None else 0.07,
                "forecast": [4.5] * h,
                "params": {"mock": True},
                "feature_importances": {},
            }

        _fn.__name__ = func_name
        return _fn

    for attr, display in [
        ("train_arima", "ARIMA"),
        ("train_holt_winters", "Holt-Winters"),
        ("train_theta", "Theta Method"),
        ("train_xgboost", "XGBoost (Optuna)"),
        ("train_lightgbm", "LightGBM (Optuna)"),
        ("train_catboost", "CatBoost (Optuna)"),
        ("train_elasticnet", "ElasticNet (Optuna)"),
        ("train_nbeats", "N-BEATS (NeuralForecast)"),
        ("train_lstm_keras", "LSTM (Keras)"),
        ("train_lstm_torch", "LSTM (PyTorch)"),
    ]:
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _fast_mock(attr, display))

    def blocked_prophet(*args, **kwargs):
        time.sleep(8.0)
        return {"model_name": "Prophet", "mae": 0.1, "rmse": 0.2, "forecast": [4.5] * 30}

    blocked_prophet.__name__ = "train_prophet"
    monkeypatch.setattr("backend.automl.orchestrator.train_prophet", blocked_prophet)

    logs = []
    t0 = time.perf_counter()
    res = run_automl_tournament(df, horizon=30, timeout=1, log_callback=logs.append)
    elapsed = time.perf_counter() - t0

    assert elapsed < 4.5, f"El torneo tardó demasiado ({elapsed:.2f}s); debería cortar por timeout"
    scoreboard_models = [row["model"] for row in res["scoreboard"]]
    assert "Prophet" not in scoreboard_models
    assert len(scoreboard_models) >= 1
    assert any("Timeout" in msg or "timeout" in msg.lower() for msg in logs)


# ============================================================================
# BE-08: lifespan en FastAPI, apagado limpio del watcher y downloads_dir portable
# ============================================================================


def test_be08_lifespan_arranca_y_detiene_watcher_limpiamente(monkeypatch):
    """
    La app debe usar lifespan (sin @app.on_event('startup')) y detener el watcher_thread
    limpiamente al salir del context manager TestClient(app).
    """
    import backend.main as main_mod

    # Verificar que ya no exista handler deprecado on_event startup ni función startup_event
    assert not hasattr(main_mod, "startup_event")
    assert main_mod.app.router.lifespan_context is not None

    monkeypatch.setenv("ENABLE_BACKGROUND_WATCHER", "true")
    monkeypatch.setattr(main_mod, "check_and_import_local_downloads", lambda *a, **kw: (None, 0))
    monkeypatch.setattr(main_mod, "sync_cbf_historical_data_from_web", lambda: 0)

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        watcher = getattr(app.state, "watcher_thread", None)
        assert watcher is not None
        assert watcher.is_alive()

    assert not watcher.is_alive()


def test_be08_downloads_dir_inyectable_y_env_sin_ruta_personal(tmp_path, monkeypatch):
    """
    check_and_import_local_downloads debe aceptar downloads_dir=str(tmp_path) y
    resolver CBF_DOWNLOADS_DIR sin depender de rutas personales hardcodeadas.
    """
    csv_path = tmp_path / "tab.csv"
    csv_path.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    registry_path = tmp_path / "processed_downloads.json"

    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_path))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_path))
    monkeypatch.setattr("backend.data.ingestion_manager.PROCESSED_REGISTRY_FILE", str(registry_path))

    downloads_dir = tmp_path / "descargas"
    downloads_dir.mkdir()

    excel_file = downloads_dir / "Tasas-TAB-TADO-Historicas-2026.xlsx"
    data = np.full((8, 12), None, dtype=object)
    df_dummy = pd.DataFrame(data)
    df_dummy.iloc[5, 2] = datetime(2026, 5, 19)
    df_dummy.iloc[5, 9] = 5.41
    df_dummy.to_excel(excel_file, header=False, index=False)

    # 1. Vía parámetro explícito downloads_dir
    f_path, net_added = ingestion_manager.check_and_import_local_downloads(
        downloads_dir=str(downloads_dir)
    )
    assert f_path == str(excel_file)
    assert net_added == 1

    # 2. Vía variable de entorno CBF_DOWNLOADS_DIR con archivo nuevo
    excel_file_2 = downloads_dir / "Tasas-TAB-TADO-Historicas-2026-b.xlsx"
    df_dummy_2 = pd.DataFrame(np.full((8, 12), None, dtype=object))
    df_dummy_2.iloc[5, 2] = datetime(2026, 5, 20)
    df_dummy_2.iloc[5, 9] = 5.44
    df_dummy_2.to_excel(excel_file_2, header=False, index=False)

    monkeypatch.setenv("CBF_DOWNLOADS_DIR", str(downloads_dir))
    f_path_2, net_added_2 = ingestion_manager.check_and_import_local_downloads()
    assert f_path_2 == str(excel_file_2)
    assert net_added_2 == 1


# ============================================================================
# BE-09: Hashing SHA-256 en firma de caché y processed_downloads + active_horizon
# ============================================================================


def test_be09_firma_sha256_detecta_edicion_historica_e_invalida_cache(tmp_path, monkeypatch):
    """
    Modificar una tasa histórica intermedia en df_tab (sin cambiar len ni max_date)
    debe cambiar el SHA-256 de compute_data_signature_base e invalidar el caché.
    """
    import backend.main as main_mod

    assert hasattr(main_mod, "compute_data_signature_base")

    dates = pd.bdate_range("2025-01-01", periods=100)
    df_tab_1 = pd.DataFrame({"Tasa_TAB": np.full(100, 5.0)}, index=dates)
    df_tab_2 = df_tab_1.copy()
    df_tab_2.iloc[50, 0] = 5.25  # Edición intermedia: mismo len y mismo index.max()

    df_exo = pd.DataFrame({"TPM": np.full(100, 5.0), "IPC": np.full(100, 0.3)}, index=dates)

    sig_1 = main_mod.compute_data_signature_base(df_tab_1, df_exo)
    sig_2 = main_mod.compute_data_signature_base(df_tab_2, df_exo)

    assert len(sig_1) == 64  # SHA-256 hex
    assert sig_1 != sig_2

    # Verificar invalidación real de caché en execute_pipeline
    cache_path = tmp_path / "cache.json"
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(cache_path))

    current_tab = {"df": df_tab_1}
    tournament_calls = []

    monkeypatch.setattr("backend.main.get_tab_data", lambda: current_tab["df"])
    monkeypatch.setattr("backend.main.get_exogenous_data", lambda start_year=2023: df_exo)
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", lambda df, exo: df)

    def mock_tournament(df, horizon=30, log_callback=None):
        tournament_calls.append((horizon, float(df["Tasa_TAB"].iloc[50])))
        return {"winner": "ARIMA", "winner_metrics": {"mae": 0.01}, "scoreboard": []}

    monkeypatch.setattr("backend.main.run_automl_tournament", mock_tournament)

    state_manager.reset_idle()
    main_mod.execute_pipeline(30)
    assert len(tournament_calls) == 1

    # Mismos datos -> hit de caché (no vuelve a ejecutar torneo)
    main_mod.execute_pipeline(30)
    assert len(tournament_calls) == 1

    # Cambio histórico intermedio -> invalida caché automáticamente y reentrena
    current_tab["df"] = df_tab_2
    main_mod.execute_pipeline(30)
    assert len(tournament_calls) == 2
    assert tournament_calls[-1] == (30, 5.25)
    state_manager.reset_idle()


def test_be09_processed_downloads_sha256_dedup_y_multiples_archivos_orden_cronologico(tmp_path, monkeypatch):
    """
    processed_downloads.json debe usar SHA-256 del binario .xlsx:
    - Un archivo duplicado con distinto nombre/mtime NO debe reimportarse.
    - Múltiples archivos nuevos se procesan todos en orden cronológico ascendente (mtime).
    """
    csv_path = tmp_path / "tab.csv"
    csv_path.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    registry_path = tmp_path / "processed_downloads.json"

    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_path))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_path))
    monkeypatch.setattr("backend.data.ingestion_manager.PROCESSED_REGISTRY_FILE", str(registry_path))

    downloads_dir = tmp_path / "downloads"
    downloads_dir.mkdir()

    # Archivo 1 (más antiguo): fecha 19-05-2026 con tasa 5.40
    file_old = downloads_dir / "Tasas-TAB-TADO-Historicas-old.xlsx"
    df1 = pd.DataFrame(np.full((8, 12), None, dtype=object))
    df1.iloc[5, 2] = datetime(2026, 5, 19)
    df1.iloc[5, 9] = 5.40
    df1.to_excel(file_old, header=False, index=False)

    # Archivo 2 (más reciente): sobrescribe fecha 19-05-2026 con tasa 5.99 y añade 20-05-2026
    file_new = downloads_dir / "Tasas-TAB-TADO-Historicas-new.xlsx"
    df2 = pd.DataFrame(np.full((8, 12), None, dtype=object))
    df2.iloc[5, 2] = datetime(2026, 5, 19)
    df2.iloc[5, 9] = 5.99
    df2.iloc[6, 2] = datetime(2026, 5, 20)
    df2.iloc[6, 9] = 6.05
    df2.to_excel(file_new, header=False, index=False)

    os.utime(file_old, (1700000100, 1700000100))
    os.utime(file_new, (1700000200, 1700000200))

    # Primer escaneo debe procesar ambos archivos en orden cronológico ascendente (old -> new)
    last_path, net_added = ingestion_manager.check_and_import_local_downloads(
        downloads_dir=str(downloads_dir)
    )
    assert last_path == str(file_new)
    assert net_added == 2  # +1 (19-05) + 1 (20-05)

    df_csv = pd.read_csv(csv_path, sep=";", decimal=",", encoding="utf-8")
    row_19 = df_csv[df_csv["Fecha"] == "19-05-2026"]
    # Como file_new tiene mtime mayor, debe procesarse después y prevalecer su valor 5.99
    assert float(row_19.iloc[0]["Tasa_TAB"]) == pytest.approx(5.99)

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(registry) == 2
    assert all(len(k) == 64 for k in registry.keys())

    # Copiar file_new con otro nombre y distinto mtime -> mismo SHA-256 binario => NO reimportar
    file_dup = downloads_dir / "Tasas-TAB-TADO-Historicas-copia.xlsx"
    shutil.copyfile(file_new, file_dup)
    os.utime(file_dup, (1700000999, 1700000999))

    dup_path, dup_added = ingestion_manager.check_and_import_local_downloads(
        downloads_dir=str(downloads_dir)
    )
    assert dup_path is None
    assert dup_added == 0


def test_be09_watcher_reentrena_con_active_horizon(monkeypatch):
    """
    Si el usuario activó horizonte 180, el watcher_thread debe disparar trigger_retrain(180)
    usando state_manager.get_active_horizon() y nunca 30 fijo.
    """
    import backend.main as main_mod

    state_manager.reset_idle(active_horizon=180)
    triggered_horizons = []

    monkeypatch.setattr(
        main_mod,
        "check_and_import_local_downloads",
        lambda *a, **kw: ("Tasas-TAB-TADO-Historicas-2026.xlsx", 2),
    )
    monkeypatch.setattr(main_mod, "sync_cbf_historical_data_from_web", lambda: 0)
    monkeypatch.setattr(
        main_mod,
        "trigger_retrain",
        lambda horizon=None, background_tasks=None: triggered_horizons.append(horizon) or True,
    )

    assert hasattr(main_mod, "_run_watcher_iteration")
    main_mod._run_watcher_iteration(last_web_sync_time=time.time())

    assert triggered_horizons == [180]
    state_manager.reset_idle()

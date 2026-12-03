import ast
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_sample_df(periods: int = 80, seed: int = 42) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=periods)
    rng = np.random.default_rng(seed)
    y = 4.5 + np.cumsum(rng.normal(0.0, 0.02, size=periods))
    return pd.DataFrame(
        {
            "Tasa_TAB": y,
            "Tasa_TAB_lag_1": pd.Series(y).shift(1).bfill().to_numpy(),
            "Rolling_Mean_7": pd.Series(y).shift(1).rolling(7, min_periods=1).mean().bfill().to_numpy(),
            "TPM": np.linspace(5.0, 4.75, periods),
            "IPC": np.full(periods, 0.3),
        },
        index=dates,
    )


# ============================================================================
# BE-10: Configuración Centralizada (Settings) y Cero Artefactos en Raíz
# ============================================================================


def test_be10_settings_derivacion_data_dir_y_defaults(monkeypatch, tmp_path):
    """Settings(BaseSettings) debe usar prefijo TAB_, derivar rutas desde TAB_DATA_DIR y conservar defaults."""
    from backend.config import Settings

    for key in list(os.environ.keys()):
        if key.startswith("TAB_") or key == "CBF_DOWNLOADS_DIR":
            monkeypatch.delenv(key, raising=False)

    default_cfg = Settings()
    assert default_cfg.csv_path.name == "Tasa TAB UF 360 .csv"
    assert default_cfg.csv_path.parent == REPO_ROOT
    assert default_cfg.cache_file_path.parent == REPO_ROOT
    assert default_cfg.history_file_path.parent == REPO_ROOT
    assert default_cfg.registry_file_path.parent == REPO_ROOT
    assert default_cfg.global_seed == 42

    data_dir = tmp_path / "runtime_data"
    monkeypatch.setenv("TAB_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TAB_GLOBAL_SEED", "123")
    custom_cfg = Settings()
    assert custom_cfg.data_dir == data_dir
    assert custom_cfg.csv_path == data_dir / "Tasa TAB UF 360 .csv"
    assert custom_cfg.cache_file_path == data_dir / "automl_results_cache.json"
    assert custom_cfg.history_file_path == data_dir / "automl_history.json"
    assert custom_cfg.registry_file_path == data_dir / "processed_downloads.json"
    assert custom_cfg.global_seed == 123

    # Sobreescritura explícita individual prevalece sobre TAB_DATA_DIR
    override_csv = tmp_path / "otro.csv"
    monkeypatch.setenv("TAB_CSV_PATH", str(override_csv))
    override_cfg = Settings()
    assert override_cfg.csv_path == override_csv


def test_be10_catboost_nbeats_y_persistencia_cero_artefactos_en_raiz(tmp_path, monkeypatch):
    """
    Con TAB_* apuntando a tmp_path, entrenar CatBoost y NBEATS reales y persistir
    historial/caché/CSV no debe crear ni modificar artefactos en la raíz del repositorio,
    ni lanzar TypeError en NBEATS.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = data_dir / "Tasa TAB UF 360 .csv"
    csv_path.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")

    monkeypatch.setenv("TAB_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TAB_CSV_PATH", str(csv_path))
    monkeypatch.setenv("TAB_CACHE_FILE_PATH", str(data_dir / "automl_results_cache.json"))
    monkeypatch.setenv("TAB_HISTORY_FILE_PATH", str(data_dir / "automl_history.json"))
    monkeypatch.setenv("TAB_REGISTRY_FILE_PATH", str(data_dir / "processed_downloads.json"))
    monkeypatch.setenv("TAB_RUNTIME_DIR", str(tmp_path / "runtime"))

    tracked_artifacts = [
        REPO_ROOT / "catboost_info",
        REPO_ROOT / "lightning_logs",
        REPO_ROOT / "Tasa TAB UF 360 .csv",
        REPO_ROOT / "automl_results_cache.json",
        REPO_ROOT / "automl_history.json",
        REPO_ROOT / "processed_downloads.json",
    ]
    before_state = {
        p: (p.exists(), p.stat().st_mtime_ns if p.exists() else None)
        for p in tracked_artifacts
    }

    from backend.automl.orchestrator import log_tournament_results
    from backend.data.ingestion_manager import append_and_deduplicate
    from backend.models.advanced_dl import train_nbeats
    from backend.models.boost_models import train_catboost

    df = _make_sample_df(periods=65)
    df_train, df_test = df.iloc[:-5], df.iloc[-5:]

    res_cat = train_catboost(df_train, df_test, timeout=10, seed=42)
    assert "error" not in res_cat, f"CatBoost falló: {res_cat}"
    assert len(res_cat["forecast"]) == 5

    res_nb = train_nbeats(df_train, df_test, timeout=30, seed=42)
    assert "error" not in res_nb, f"N-BEATS falló: {res_nb}"
    assert len(res_nb["forecast"]) == 5

    append_and_deduplicate(pd.DataFrame([{"Fecha": "2026-05-19", "Tasa_TAB": 5.40}]))
    log_tournament_results("CatBoost (Optuna)", {"mae": 0.05}, {"depth": 4}, [])

    after_state = {
        p: (p.exists(), p.stat().st_mtime_ns if p.exists() else None)
        for p in tracked_artifacts
    }
    assert after_state == before_state
    assert not (Path.cwd() / "catboost_info").exists()
    assert not (Path.cwd() / "lightning_logs").exists()
    assert (data_dir / "automl_history.json").exists()


def test_be10_docker_compose_define_tab_data_dir():
    """docker-compose.yml debe configurar TAB_DATA_DIR=/app/data y volumen /app/data."""
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "TAB_DATA_DIR=/app/data" in compose
    assert "/app/data" in compose


# ============================================================================
# BE-11: Observabilidad, /health, run_id, 0 prints, Exógenas Degradadas, Límites
# ============================================================================


def test_be11_health_endpoint_y_docker_healthcheck(tmp_path, monkeypatch):
    """GET /health retorna 200 con CSV legible y 503 cuando CSV_PATH no existe; Dockerfile/Compose definen healthcheck."""
    from backend.main import app

    csv_ok = tmp_path / "tab_ok.csv"
    csv_ok.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setenv("TAB_CSV_PATH", str(csv_ok))
    monkeypatch.setenv("TAB_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_ok))

    client = TestClient(app)
    res_ok = client.get("/health")
    assert res_ok.status_code == 200
    body_ok = res_ok.json()
    assert body_ok["status"] == "healthy"
    assert body_ok["csv_readable"] is True
    assert body_ok["disk_writable"] is True

    missing_csv = tmp_path / "no_existe.csv"
    monkeypatch.setenv("TAB_CSV_PATH", str(missing_csv))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(missing_csv))

    res_fail = client.get("/health")
    assert res_fail.status_code == 503
    body_fail = res_fail.json()
    assert body_fail["status"] == "unhealthy"
    assert body_fail["csv_readable"] is False

    dockerfile = (REPO_ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    assert "HEALTHCHECK" in dockerfile
    assert "/health" in dockerfile

    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "healthcheck:" in compose
    assert "/health" in compose


def test_be11_cero_prints_en_codigo_productivo_y_logging_con_run_id(caplog, tmp_path, monkeypatch):
    """Cero llamadas print() en todo el código productivo de backend/ y logs estructurados con run_id."""
    prod_files = [
        path
        for path in sorted((REPO_ROOT / "backend").rglob("*.py"))
        if "tests" not in path.parts
    ]
    assert len(prod_files) >= 13
    for path in prod_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                pytest.fail(f"Se encontró print() prohibido en {path}:{node.lineno}")

    from backend.main import execute_pipeline, state_manager

    state_manager.reset_idle()
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(tmp_path / "cache.json"))
    df_tab = _make_sample_df(periods=60)[["Tasa_TAB"]]
    df_exo = _make_sample_df(periods=60)[["TPM", "IPC"]]
    monkeypatch.setattr("backend.main.get_tab_data", lambda: df_tab)
    monkeypatch.setattr("backend.main.get_exogenous_data", lambda start_year=2023: df_exo)
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", lambda df, exo: df)
    monkeypatch.setattr(
        "backend.main.run_automl_tournament",
        lambda df, **kw: {"winner": "ARIMA", "winner_metrics": {"mae": 0.1}, "scoreboard": []},
    )

    with caplog.at_level("INFO"):
        execute_pipeline(30)

    run_ids = {
        getattr(rec, "run_id", None)
        for rec in caplog.records
        if getattr(rec, "run_id", "-") != "-"
    }
    assert len(run_ids) >= 1
    assert all(isinstance(rid, str) and len(rid) == 8 for rid in run_ids)
    state_manager.reset_idle()


def test_be11_fallo_mindicador_no_cachea_fallback_y_propaga_exogenous_degraded(tmp_path, monkeypatch):
    """Si mindicador.cl falla, no se cachea 'error_fallback_sig' y /status expone exogenous_degraded=True."""
    from backend.data import external_api
    from backend.main import app, execute_pipeline, state_manager

    external_api.clear_exogenous_cache()
    state_manager.reset_idle()
    cache_path = tmp_path / "cache.json"
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(cache_path))

    df_tab = _make_sample_df(periods=80)[["Tasa_TAB"]]
    monkeypatch.setattr("backend.main.get_tab_data", lambda: df_tab)
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", lambda df, exo: df)
    monkeypatch.setattr(
        "backend.main.run_automl_tournament",
        lambda df, **kw: {"winner": "ARIMA", "winner_metrics": {"mae": 0.1}, "scoreboard": []},
    )

    def broken_mindicador(*args, **kwargs):
        raise requests.ConnectionError("mindicador.cl caído")

    monkeypatch.setattr(requests, "get", broken_mindicador)
    # Restaurar acceso real al get_exogenous_data de external_api en main
    monkeypatch.setattr("backend.main.get_exogenous_data", external_api.get_exogenous_data)

    execute_pipeline(30)

    client = TestClient(app)
    res = client.get("/api/automl/status")
    assert res.status_code == 200
    body = res.json()
    assert body["exogenous_degraded"] is True
    assert body.get("cache_signature") != "error_fallback_sig"
    assert state_manager.get_data_signature_base() != "error_fallback_sig"
    if cache_path.exists():
        assert "error_fallback_sig" not in cache_path.read_text(encoding="utf-8")
    state_manager.reset_idle()


def test_be11_cache_hit_no_duplica_logs_y_limites_max_ui_logs_y_history(tmp_path, monkeypatch):
    """Cache hit no duplica logs; MAX_UI_LOGS=500 y MAX_HISTORY_ENTRIES=200 se respetan."""
    from backend.automl.orchestrator import (
        MAX_HISTORY_ENTRIES,
        get_tournament_history,
        log_tournament_results,
    )
    from backend.main import MAX_UI_LOGS, add_log, execute_pipeline, state_manager

    assert MAX_UI_LOGS == 500
    assert MAX_HISTORY_ENTRIES == 200

    # 1. Cache hit no duplica logs
    state_manager.reset_idle()
    cache_path = tmp_path / "cache.json"
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(cache_path))

    df_tab = _make_sample_df(periods=60)[["Tasa_TAB"]]
    df_exo = _make_sample_df(periods=60)[["TPM", "IPC"]]
    monkeypatch.setattr("backend.main.get_tab_data", lambda: df_tab)
    monkeypatch.setattr("backend.main.get_exogenous_data", lambda start_year=2023: df_exo)
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", lambda df, exo: df)
    monkeypatch.setattr(
        "backend.main.run_automl_tournament",
        lambda df, **kw: {"winner": "ARIMA", "winner_metrics": {"mae": 0.1}, "scoreboard": []},
    )

    execute_pipeline(30)
    logs_run1 = list(state_manager.get_status_snapshot()["logs"])
    execute_pipeline(30)  # cache hit
    logs_run2 = list(state_manager.get_status_snapshot()["logs"])
    assert logs_run2 == logs_run1

    # 2. MAX_UI_LOGS = 500
    state_manager.reset_idle()
    for i in range(560):
        add_log(f"msg-{i}")
    snap = state_manager.get_status_snapshot()
    assert len(snap["logs"]) == 500
    assert "msg-559" in snap["logs"][-1]
    assert "msg-0" not in snap["logs"][0]
    state_manager.reset_idle()

    # 3. MAX_HISTORY_ENTRIES = 200
    hist_path = tmp_path / "automl_history.json"
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(hist_path))
    for i in range(205):
        log_tournament_results(f"Model-{i}", {"mae": float(i)}, {"idx": i}, [])
    history = get_tournament_history()
    assert len(history) == 200
    assert history[0]["model_name"] == "Model-5"
    assert history[-1]["model_name"] == "Model-204"


# ============================================================================
# BE-12: Imports Limpios, Lazy Imports, Tiempo < 1s e Inyección de Servicios
# ============================================================================


def test_be12_import_limpio_rapido_sin_lazy_deps_ni_sys_path_duplicados(tmp_path):
    """
    Desde un cwd externo (tmp_path) y con PYTHONPATH=<repo>, importar backend.main y
    backend.automl.orchestrator tarda < 1.0s, no carga tensorflow/torch/neuralforecast/prophet,
    no duplica módulos en sys.modules y no usa sys.path.insert/append en backend/.
    """
    for py_file in (REPO_ROOT / "backend").rglob("*.py"):
        if "tests" in py_file.parts:
            continue
        src = py_file.read_text(encoding="utf-8")
        assert "sys.path.insert" not in src, f"sys.path.insert encontrado en {py_file}"
        assert "sys.path.append" not in src, f"sys.path.append encontrado en {py_file}"

    probe_code = (
        "import json, sys, time\n"
        "import fastapi, pandas, numpy, pydantic_settings, httpx, requests, holidays\n"
        "t0 = time.perf_counter()\n"
        "import backend.main\n"
        "import backend.automl.orchestrator\n"
        "elapsed = time.perf_counter() - t0\n"
        "heavy = [m for m in ('tensorflow', 'torch', 'neuralforecast', 'prophet', 'statsmodels') if m in sys.modules]\n"
        "non_prefixed = [m for m in sys.modules if m.startswith(('data.', 'models.', 'automl.', 'utils.', 'features.', 'eda.'))]\n"
        "print(json.dumps({'elapsed': elapsed, 'heavy': heavy, 'non_prefixed': non_prefixed}))\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["elapsed"] < 1.0, f"Import de módulos backend demasiado lento: {info['elapsed']:.3f}s"
    assert info["heavy"] == [], f"Se cargaron módulos pesados en import: {info['heavy']}"
    assert info["non_prefixed"] == [], f"Módulos duplicados sin prefijo backend.: {info['non_prefixed']}"


def test_be12_servicios_inyectados_via_app_state_y_depends():
    """CacheService, PipelineService y WatcherService deben estar en app.state e inyectarse vía Depends."""
    from backend.main import app, get_cache_service, get_pipeline_service, get_watcher_service
    from backend.services.cache_service import CacheService
    from backend.services.pipeline_service import PipelineService
    from backend.services.watcher_service import WatcherService

    assert isinstance(app.state.cache_service, CacheService)
    assert isinstance(app.state.pipeline_service, PipelineService)
    assert isinstance(app.state.watcher_service, WatcherService)

    class StubCacheService:
        def get_status_snapshot(self):
            return {
                "status": "completed",
                "eda": {"stub": True},
                "automl": {"winner": "StubWinner"},
                "logs": ["inyectado"],
                "cache_signature": "stub_sig",
                "exogenous_degraded": False,
                "active_horizon": 30,
            }

        def resolve_status_for_horizon(self, horizon: int):
            return self.get_status_snapshot()

    class StubPipelineService:
        def try_start(self, horizon: int, background_tasks=None):
            return {"message": f"Stub iniciado {horizon}", "started": True, "horizon": horizon}

    app.dependency_overrides[get_cache_service] = lambda: StubCacheService()
    app.dependency_overrides[get_pipeline_service] = lambda: StubPipelineService()
    try:
        client = TestClient(app)
        res_status = client.get("/api/automl/status")
        assert res_status.status_code == 200
        assert res_status.json()["automl"]["winner"] == "StubWinner"

        res_start = client.post("/api/automl/start?horizon=90")
        assert res_start.status_code == 200
        assert res_start.json()["message"] == "Stub iniciado 90"
    finally:
        app.dependency_overrides.clear()

    bat_text = (REPO_ROOT / "Iniciar_TAB_AutoML.bat").read_text(encoding="utf-8")
    assert "uvicorn backend.main:app" in bat_text
    assert "--app-dir" not in bat_text


# ============================================================================
# BE-13: Reproducibilidad Real, PYTHONHASHSEED=42 y Propagación de Semilla
# ============================================================================


def test_be13_reproducibility_helpers_env_y_determinismo_optuna_y_modelos():
    """
    reproducibility.py provee generadores aislados, Dockerfile/.bat fijan PYTHONHASHSEED=42,
    y dos corridas independientes con seed=42 replican parámetros Optuna y predicciones.
    """
    from backend.models import boost_models
    from backend.utils import reproducibility

    assert hasattr(reproducibility, "create_numpy_rng")
    assert hasattr(reproducibility, "create_torch_generator")

    rng1 = reproducibility.create_numpy_rng(42)
    rng2 = reproducibility.create_numpy_rng(42)
    assert np.allclose(rng1.random(5), rng2.random(5))

    g1 = reproducibility.create_torch_generator(42)
    g2 = reproducibility.create_torch_generator(42)
    import torch

    assert torch.allclose(torch.rand(5, generator=g1), torch.rand(5, generator=g2))

    dockerfile = (REPO_ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    assert "PYTHONHASHSEED=42" in dockerfile

    bat_text = (REPO_ROOT / "Iniciar_TAB_AutoML.bat").read_text(encoding="utf-8")
    assert "PYTHONHASHSEED=42" in bat_text

    df = _make_sample_df(periods=90, seed=7)
    df_train, df_test = df.iloc[:-8], df.iloc[-8:]

    r1 = boost_models.train_lightgbm(df_train, df_test, timeout=10, seed=42)
    r2 = boost_models.train_lightgbm(df_train, df_test, timeout=10, seed=42)
    assert "error" not in r1 and "error" not in r2
    assert r1["params"] == r2["params"]
    assert np.allclose(r1["forecast"], r2["forecast"], atol=1e-6)


def test_be13_global_seed_se_propaga_desde_settings_a_torneo(tmp_path, monkeypatch):
    """Settings.global_seed debe propagarse desde execute_pipeline hacia run_automl_tournament(..., seed=...)."""
    from backend.main import execute_pipeline, state_manager

    monkeypatch.setenv("TAB_GLOBAL_SEED", "777")
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(tmp_path / "cache.json"))
    state_manager.reset_idle()

    df_tab = _make_sample_df(periods=60)[["Tasa_TAB"]]
    df_exo = _make_sample_df(periods=60)[["TPM", "IPC"]]
    captured_seeds = []

    monkeypatch.setattr("backend.main.get_tab_data", lambda: df_tab)
    monkeypatch.setattr("backend.main.get_exogenous_data", lambda start_year=2023: df_exo)
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", lambda df, exo: df)

    def spy_tournament(df, **kwargs):
        captured_seeds.append(kwargs.get("seed"))
        return {"winner": "ARIMA", "winner_metrics": {"mae": 0.1}, "scoreboard": []}

    monkeypatch.setattr("backend.main.run_automl_tournament", spy_tournament)

    execute_pipeline(30)
    assert captured_seeds == [777]
    state_manager.reset_idle()

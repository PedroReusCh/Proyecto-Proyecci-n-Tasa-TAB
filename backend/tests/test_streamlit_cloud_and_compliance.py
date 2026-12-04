from datetime import date
import importlib
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
import pytest

from backend.automl import orchestrator

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_sample_tab_csv(csv_path: Path, periods: int = 95, seed: int = 42) -> Path:
    """Genera un archivo CSV histórico válido en formato chileno (DD-MM-YYYY;coma decimal)."""
    dates = pd.bdate_range("2025-06-02", periods=periods)
    rng = np.random.default_rng(seed)
    rates = 4.15 + np.cumsum(rng.normal(0.0, 0.015, size=periods))
    rates = np.clip(rates, 1.5, 9.5)
    lines = ["Fecha;Tasa_TAB"]
    for dt, val in zip(dates, rates):
        lines.append(f"{dt.strftime('%d-%m-%Y')};{val:.4f}".replace(".", ","))
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path


def _make_engineered_df(periods: int = 80, seed: int = 42) -> pd.DataFrame:
    """Construye un DataFrame de características causales válido para pruebas del orquestador."""
    dates = pd.bdate_range("2025-01-02", periods=periods)
    rng = np.random.default_rng(seed)
    y = 4.2 + np.cumsum(rng.normal(0.0, 0.02, size=periods))
    s = pd.Series(y, index=dates)
    return pd.DataFrame(
        {
            "Tasa_TAB": y,
            "Tasa_TAB_lag_1": s.shift(1).bfill().to_numpy(),
            "Tasa_TAB_lag_7": s.shift(7).bfill().to_numpy(),
            "Tasa_TAB_lag_30": s.shift(30).bfill().to_numpy(),
            "Rolling_Mean_7": s.shift(1).rolling(7, min_periods=1).mean().bfill().to_numpy(),
            "Rolling_Mean_30": s.shift(1).rolling(30, min_periods=1).mean().bfill().to_numpy(),
            "Rolling_Std_30": s.shift(1).rolling(30, min_periods=2).std().bfill().fillna(0.01).to_numpy(),
            "TPM": np.linspace(5.0, 4.75, periods),
            "IPC": np.full(periods, 0.3),
        },
        index=dates,
    )


def test_streamlit_cloud_deployment_artifacts_and_requirements():
    """Verifica artefactos obligatorios para Streamlit Community Cloud y compatibilidad multi-Python/Linux CPU."""
    app_py = REPO_ROOT / "app.py"
    st_cfg = REPO_ROOT / ".streamlit" / "config.toml"
    packages_txt = REPO_ROOT / "packages.txt"
    req_txt = REPO_ROOT / "requirements.txt"

    assert app_py.is_file(), "Debe existir app.py en la raíz para Streamlit Community Cloud"
    assert st_cfg.is_file(), "Debe existir .streamlit/config.toml para arranque headless en la nube"
    assert packages_txt.is_file(), "Debe existir packages.txt para dependencias nativas Linux (libgomp1)"
    assert req_txt.is_file(), "Debe existir requirements.txt en la raíz"

    parsed_toml = tomllib.loads(st_cfg.read_text(encoding="utf-8"))
    assert parsed_toml.get("server", {}).get("headless") is True
    assert parsed_toml.get("server", {}).get("maxUploadSize") == 10
    assert parsed_toml.get("server", {}).get("enableXsrfProtection", True) is not False
    assert parsed_toml.get("browser", {}).get("gatherUsageStats") is False

    pkg_lines = [
        ln.strip()
        for ln in packages_txt.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert "libgomp1" in pkg_lines
    assert all(not ln.startswith(("sudo ", "apt", "pip ")) for ln in pkg_lines)

    raw_req_lines = [
        ln.strip()
        for ln in req_txt.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert raw_req_lines[0] == "--extra-index-url https://download.pytorch.org/whl/cpu"

    req_body = "\n".join(raw_req_lines)
    for required_token in (
        "streamlit==",
        "plotly==",
        "catboost==",
        "openpyxl==",
        "httpx==",
        "pydantic-settings==",
        "beautifulsoup4==",
        "holidays==",
        'python_version >= "3.12"',
        'python_version < "3.12"',
        "tensorflow-cpu==",
        "torch==2.15.0+cpu",
    ):
        assert required_token in req_body, f"Falta '{required_token}' en requirements.txt"

    forbidden_stdlib = {"os", "sys", "math", "json", "hashlib", "datetime", "pathlib", "threading"}
    for ln in raw_req_lines[1:]:
        assert not ln.startswith("pip "), f"Comando shell inválido en requirements.txt: {ln}"
        pkg_name = ln.split(";")[0].split("==")[0].split(">=")[0].split("<")[0].strip().lower()
        assert pkg_name not in forbidden_stdlib, f"Módulo estándar '{pkg_name}' no debe figurar en requirements.txt"


def test_orchestrator_include_models_max_workers_and_import_resilience(monkeypatch, tmp_path):
    """El orquestador debe filtrar modelos por include_models sin importar DL pesados y tolerar ImportError opcional."""
    monkeypatch.setattr(orchestrator, "LOG_FILE_PATH", str(tmp_path / "history.json"))
    df = _make_engineered_df(periods=85)

    imported_modules: list[str] = []
    real_import_module = importlib.import_module

    def _spy_import(name: str, package=None):
        imported_modules.append(name)
        return real_import_module(name, package=package)

    monkeypatch.setattr(orchestrator.importlib, "import_module", _spy_import)

    subset = {"Holt-Winters", "Theta Method", "Naive (Benchmark)"}
    res = orchestrator.run_automl_tournament(
        df,
        horizon=7,
        timeout=60,
        seed=42,
        include_models=subset,
        max_workers=2,
    )

    scoreboard_names = {row["model"] for row in res["scoreboard"]}
    assert scoreboard_names == subset
    assert res["winner"] in subset
    assert len(res["future_forecast"]) == 7
    for heavy_mod in (
        "backend.models.advanced_dl",
        "backend.models.lstm_keras",
        "backend.models.lstm_torch",
        "backend.models.prophet_model",
    ):
        assert heavy_mod not in imported_modules

    with pytest.raises(ValueError, match="modelo|competencia|seleccionar"):
        orchestrator.run_automl_tournament(
            df,
            horizon=7,
            timeout=30,
            seed=42,
            include_models={"Modelo Inexistente"},
        )

    # Verificar resiliencia si un módulo opcional falla al importarse
    def _failing_dl_import(name: str, package=None):
        if name == "backend.models.advanced_dl":
            raise ImportError("neuralforecast no disponible en entorno restringido")
        return real_import_module(name, package=package)

    monkeypatch.setattr(orchestrator.importlib, "import_module", _failing_dl_import)
    monkeypatch.setattr(orchestrator, "train_nbeats", None)

    res_resilient = orchestrator.run_automl_tournament(
        df,
        horizon=7,
        timeout=60,
        seed=42,
        include_models={"N-BEATS (NeuralForecast)", "Naive (Benchmark)"},
        max_workers=1,
    )
    assert res_resilient["winner"] == "Naive (Benchmark)"


def test_cloud_runner_bootstrap_and_ingest_validation_edge_cases(monkeypatch, tmp_path):
    """Valida aislamiento de TAB_DATA_DIR e ingesta manual/archivo con casos borde de seguridad."""
    from backend.services.cloud_runner import (
        MODEL_PORTFOLIO_PROFILES,
        ensure_writable_data_dir,
        ingest_manual_tab_record,
        ingest_uploaded_tab_bytes,
    )

    assert len(MODEL_PORTFOLIO_PROFILES) >= 3
    seed_csv = _write_sample_tab_csv(tmp_path / "seed_tab.csv", periods=45)
    seed_before = seed_csv.read_text(encoding="utf-8")

    runtime_dir = tmp_path / "runtime_cloud"
    monkeypatch.delenv("TAB_DATA_DIR", raising=False)
    active_dir = ensure_writable_data_dir(seed_csv_path=seed_csv, runtime_base_dir=runtime_dir)

    assert active_dir == runtime_dir
    assert (runtime_dir / "Tasa TAB UF 360 .csv").is_file()

    # Ingreso manual válido actualiza copia aislada sin mutar semilla original
    out_manual = ingest_manual_tab_record(fecha_input=date(2026, 3, 12), tasa_input=4.37)
    assert out_manual["net_added"] == 1
    assert seed_csv.read_text(encoding="utf-8") == seed_before

    # Casos borde inválidos en ingreso manual
    with pytest.raises(ValueError):
        ingest_manual_tab_record(fecha_input=date(2026, 3, 12), tasa_input=-0.25)
    with pytest.raises(ValueError):
        ingest_manual_tab_record(fecha_input=date(2026, 3, 12), tasa_input=float("nan"))
    with pytest.raises(ValueError):
        ingest_manual_tab_record(fecha_input=date(2026, 3, 12), tasa_input=150.0)

    # Casos borde de carga de archivos
    with pytest.raises(ValueError, match="vacío"):
        ingest_uploaded_tab_bytes("datos.csv", b"")

    with pytest.raises(ValueError, match="extensión|permitida"):
        ingest_uploaded_tab_bytes("../../evil.exe", b"MZ\x90\x00")

    with pytest.raises(ValueError, match="10 MB|límite"):
        ingest_uploaded_tab_bytes("grande.csv", b"a" * (10 * 1024 * 1024 + 10))

    with pytest.raises(ValueError, match="ZIP|firma"):
        ingest_uploaded_tab_bytes("falso.xlsx", b"<html>no es excel</html>")

    with pytest.raises(ValueError, match="OLE|firma"):
        ingest_uploaded_tab_bytes("falso.xls", b"<html>no es xls</html>")

    with pytest.raises(ValueError, match="2 columnas"):
        ingest_uploaded_tab_bytes("tres_cols.csv", b"Fecha;Tasa;Extra\n13-03-2026;4,20;1\n")

    valid_csv_bytes = "Fecha;Tasa_TAB\n13-03-2026;4,42\n".encode("utf-8")
    out_upload = ingest_uploaded_tab_bytes("actualizacion.csv", valid_csv_bytes)
    assert out_upload["net_added"] == 1
    assert out_upload["discarded_rows"] == 0

    # Booleanos no deben aceptarse silenciosamente como tasa 1.0/0.0 ni como horizonte válido
    with pytest.raises(ValueError):
        ingest_manual_tab_record(fecha_input=date(2026, 3, 14), tasa_input=True)


def test_cloud_runner_horizon_bounds_and_concurrent_mutex(monkeypatch, tmp_path):
    """execute_streamlit_pipeline debe exigir 7 <= horizon <= 365 (sin booleanos) y serializar corridas concurrentes."""
    import threading
    import time
    from backend.services import cloud_runner

    runtime_dir = tmp_path / "conc_cloud"
    _write_sample_tab_csv(tmp_path / "seed_conc.csv", periods=95)
    monkeypatch.delenv("TAB_DATA_DIR", raising=False)
    cloud_runner.ensure_writable_data_dir(seed_csv_path=tmp_path / "seed_conc.csv", runtime_base_dir=runtime_dir)

    for bad_horizon in (0, 2, 6, 366, 900, True, False):
        with pytest.raises(ValueError, match="[Hh]orizonte"):
            cloud_runner.execute_streamlit_pipeline(horizon=bad_horizon, profile_key="rapido_estadistico")

    exo_dates = pd.date_range("2024-01-01", "2026-12-31", freq="D")
    fake_exo = pd.DataFrame({"TPM": 5.0, "IPC": 0.3}, index=pd.DatetimeIndex(exo_dates, name="Fecha"))
    fake_exo.attrs["exogenous_degraded"] = False
    monkeypatch.setattr(cloud_runner.external_api_mod, "get_exogenous_data", lambda *a, **kw: fake_exo.copy())

    lock = threading.Lock()
    active_runs = 0
    max_concurrent = 0

    def _spy_tournament(df_feats, **kwargs):
        nonlocal active_runs, max_concurrent
        h = int(kwargs.get("horizon", 7))
        with lock:
            active_runs += 1
            if active_runs > max_concurrent:
                max_concurrent = active_runs
        time.sleep(0.06)
        with lock:
            active_runs -= 1
        return {
            "winner": "Naive (Benchmark)",
            "winner_metrics": {"mae": 0.05, "rmse": 0.07, "mase": 1.0, "smape": 1.1, "directional_accuracy": 0.5, "bias": 0.0, "picp_95": 0.95, "winkler_score": 0.2},
            "winner_xai": {"params": {}, "feature_importances": {}},
            "scoreboard": [{"model": "Naive (Benchmark)", "mae": 0.05, "rmse": 0.07, "mase": 1.0, "smape": 1.1, "directional_accuracy": 0.5, "bias": 0.0}],
            "cv_folds": 3,
            "test_dates": ["2025-10-01"] * h,
            "actual_values": [4.2] * h,
            "forecast_values": [4.2] * h,
            "confidence_upper": [4.3] * h,
            "confidence_lower": [4.1] * h,
            "all_forecasts": {"Naive (Benchmark)": [4.2] * h},
            "future_dates": ["2025-10-02"] * h,
            "future_forecast": [4.2] * h,
            "future_upper": [4.3] * h,
            "future_lower": [4.1] * h,
        }

    monkeypatch.setattr(cloud_runner, "run_automl_tournament", _spy_tournament)

    errors: list[Exception] = []

    def _worker(h_val: int):
        try:
            cloud_runner.execute_streamlit_pipeline(horizon=h_val, profile_key="rapido_estadistico", timeout=30)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(7,))
    t2 = threading.Thread(target=_worker, args=(30,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors, f"Errores en ejecución concurrente: {errors}"
    assert max_concurrent == 1, f"Se violó la exclusión mutua en cloud_runner (max_concurrent={max_concurrent})"


def test_subprocess_lazy_imports_no_tensorflow_or_torch_in_statistical_and_cloud_profiles(tmp_path):
    """En un subproceso limpio, rapido_estadistico no debe importar tensorflow/torch/neuralforecast/prophet en sys.modules."""
    import json
    import os
    import subprocess
    import sys

    seed_csv = _write_sample_tab_csv(tmp_path / "sub_seed.csv", periods=95)
    runtime_dir = tmp_path / "sub_runtime"

    probe = (
        "import json, os, sys\n"
        "import pandas as pd\n"
        "from backend.services.cloud_runner import ensure_writable_data_dir, execute_streamlit_pipeline\n"
        "import backend.data.external_api as ext\n"
        f"ensure_writable_data_dir(seed_csv_path={str(seed_csv)!r}, runtime_base_dir={str(runtime_dir)!r})\n"
        "exo = pd.DataFrame({'TPM': 5.0, 'IPC': 0.3}, index=pd.date_range('2024-01-01', '2026-12-31', freq='D'))\n"
        "exo.attrs['exogenous_degraded'] = False\n"
        "ext.get_exogenous_data = lambda *a, **kw: exo.copy()\n"
        "out = execute_streamlit_pipeline(horizon=7, profile_key='rapido_estadistico', timeout=60)\n"
        "loaded_heavy = [m for m in ('tensorflow', 'keras', 'torch', 'neuralforecast', 'prophet') if m in sys.modules]\n"
        "print(json.dumps({'winner': out['automl']['winner'], 'loaded_heavy': loaded_heavy, 'keras_home': os.environ.get('KERAS_HOME', ''), 'mpl_dir': os.environ.get('MPLCONFIGDIR', '')}))\n"
    )
    env = os.environ.copy()
    env.pop("KERAS_HOME", None)
    env.pop("MPLCONFIGDIR", None)
    env.pop("TAB_DATA_DIR", None)
    env["PYTHONPATH"] = str(REPO_ROOT)

    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["loaded_heavy"] == [], f"Se importaron librerías pesadas innecesarias en perfil ligero: {payload['loaded_heavy']}"
    assert payload["keras_home"], "ensure_writable_data_dir debe configurar KERAS_HOME escribible"
    assert payload["mpl_dir"], "ensure_writable_data_dir debe configurar MPLCONFIGDIR escribible"


def test_run_tests_script_resolves_relative_targets_and_formats_clean_banner():
    """run_tests.py debe resolver rutas relativas respecto a la raíz y no imprimir 80 saltos de línea '='."""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run_tests.py"), "backend/tests/test_engineering.py"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    assert proc.returncode == 0, f"run_tests.py falló con ruta relativa:\n{proc.stdout}\n{proc.stderr}"
    assert "test_engineering.py" in proc.stdout
    assert "\n=\n=\n=" not in proc.stdout, "run_tests.py imprimió separador vertical roto '=\\n=\\n='"


def test_app_forecast_figure_resilience_and_degraded_cache_non_poisoning(monkeypatch, tmp_path):
    """_build_forecast_figure debe tolerar longitudes desiguales/nulos y app.py no debe envenenar el caché global en modo degradado."""
    from streamlit.testing.v1 import AppTest
    import importlib.util

    spec = importlib.util.spec_from_file_location("tab_streamlit_app_under_test", str(REPO_ROOT / "app.py"))
    assert spec is not None and spec.loader is not None
    runtime_dir = tmp_path / "fig_data"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    _write_sample_tab_csv(runtime_dir / "Tasa TAB UF 360 .csv", periods=95)
    monkeypatch.setenv("TAB_DATA_DIR", str(runtime_dir))
    monkeypatch.setenv("TAB_RUNTIME_DIR", str(tmp_path / "fig_runtime"))

    exo_ok = pd.DataFrame(
        {"TPM": 5.0, "IPC": 0.3},
        index=pd.DatetimeIndex(pd.date_range("2024-01-01", "2026-12-31", freq="D"), name="Fecha"),
    )
    exo_ok.attrs["exogenous_degraded"] = False
    monkeypatch.setattr("backend.data.external_api.get_exogenous_data", lambda *a, **kw: exo_ok.copy())

    app_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app_mod)

    # 1. Resiliencia ante longitudes desiguales, None y NaN en _build_forecast_figure
    irregular_automl = {
        "winner": "ARIMA",
        "test_dates": ["2026-01-02", "2026-01-05", "2026-01-06"],
        "actual_values": [4.1, None, float("nan"), 4.3],
        "forecast_values": [None, 4.15, 4.20, 4.25, 4.30],
        "confidence_lower": [None, 4.00, 4.05],
        "confidence_upper": [None, 4.30, 4.35, 4.40],
        "future_dates": ["2026-01-07", "2026-01-08"],
        "future_forecast": [4.22, None, 4.28],
        "future_lower": [4.05, 4.06],
        "future_upper": [4.40],
        "all_forecasts": {
            "Theta Method": [None, 4.12, float("nan"), 4.18, 4.21],
        },
    }
    fig = app_mod._build_forecast_figure(irregular_automl, ["Theta Method"])
    for trace in fig.data:
        assert len(trace.x) == len(trace.y), f"Traza '{trace.name}' con ejes desalineados: {len(trace.x)} != {len(trace.y)}"

    # 2. Corrida degradada transitoria no debe quedar atrapada en el caché global cuando mindicador.cl se recupera
    app_mod._cached_run_pipeline.clear()
    calls = {"n": 0}

    def _flaky_exo(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            deg = pd.DataFrame()
            deg.attrs["exogenous_degraded"] = True
            return deg
        return exo_ok.copy()

    monkeypatch.setattr("backend.data.external_api.get_exogenous_data", _flaky_exo)

    at1 = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=90)
    at1.run()
    assert any("Modo Exógeno Degradado" in w.value for w in at1.warning)

    # Una nueva sesión posterior debe reintentar y recuperarse automáticamente sin requerir clear manual
    at2 = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=90)
    at2.run()
    assert not any("Modo Exógeno Degradado" in w.value for w in at2.warning), (
        "El caché global retuvo el estado exogenous_degraded=True tras recuperarse mindicador.cl"
    )


def test_compliance_audit_service_real_checks_and_failure_detection(tmp_path):
    """La auditoría programática debe aprobar al 100% sobre el repositorio real y detectar fallos reales en directorios incompletos."""
    from backend.services.compliance_service import run_compliance_audit

    audit = run_compliance_audit(repo_root=REPO_ROOT)
    assert audit["overall_passed"] is True, f"Fallos detectados en auditoría: {[c for c in audit['checks'] if not c['passed']]}"
    assert audit["failed_checks"] == 0
    assert audit["compliance_pct"] == 100.0
    assert audit["total_checks"] >= 24

    check_ids = {c["id"] for c in audit["checks"]}
    for required_id in (
        "DOC-01",
        "DOC-02",
        "DOC-03",
        "BE-CFG",
        "BE-SSRF",
        "BE-UPL",
        "BE-DOC",
        "BE-SCH",
        "BE-CONC",
        "BE-SHA",
        "BE-OBS",
        "BE-AST",
        "BE-RNG",
        "ML-CAUSAL",
        "ML-ORAC",
        "ML-EXOG",
        "ML-CAL",
        "ML-CONF",
        "ML-HPO",
        "ML-COV",
        "FE-MOD",
        "FE-POLL",
        "FE-A11Y",
        "CLD-ST",
        "CLD-LAZY",
    ):
        assert required_id in check_ids, f"Falta control obligatorio '{required_id}' en run_compliance_audit"

    categories = {c["category"] for c in audit["checks"]}
    for expected_cat in (
        "Documentación Raíz",
        "Seguridad y Config 12-Factor",
        "Concurrencia y Observabilidad",
        "Rigor MLOps (Enfoque A y Conformal)",
        "Frontend Modular y Calidad",
        "Despliegue Cloud Streamlit",
    ):
        assert expected_cat in categories

    # Caso adversario: directorio vacío debe reprobar las verificaciones de archivos/contratos
    broken_audit = run_compliance_audit(repo_root=tmp_path)
    assert broken_audit["overall_passed"] is False
    assert broken_audit["failed_checks"] > 0
    assert broken_audit["compliance_pct"] < 100.0


def test_streamlit_app_end_to_end_headless_and_degraded_exogenous(monkeypatch, tmp_path):
    """Ejecuta app.py de extremo a extremo con AppTest verificando renderizado limpio y modo exógeno degradado."""
    from streamlit.testing.v1 import AppTest

    runtime_dir = tmp_path / "st_app_data"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    _write_sample_tab_csv(runtime_dir / "Tasa TAB UF 360 .csv", periods=95)
    monkeypatch.setenv("TAB_DATA_DIR", str(runtime_dir))
    monkeypatch.setenv("TAB_RUNTIME_DIR", str(tmp_path / "st_runtime"))

    exo_dates = pd.date_range("2024-01-01", "2026-12-31", freq="D")
    fake_exo = pd.DataFrame(
        {"TPM": 5.0, "IPC": 0.3},
        index=pd.DatetimeIndex(exo_dates, name="Fecha"),
    )
    fake_exo.attrs["exogenous_degraded"] = False
    monkeypatch.setattr("backend.data.external_api.get_exogenous_data", lambda *a, **kw: fake_exo.copy())

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=90)
    at.run()

    assert len(at.exception) == 0, f"Excepción inesperada en app.py: {at.exception}"
    assert len(at.error) == 0, f"Error renderizado en app.py: {[e.value for e in at.error]}"
    assert len(at.metric) >= 4
    assert len(at.tabs) >= 4

    # Modo degradado cuando mindicador.cl falla no debe romper la aplicación
    degraded_exo = pd.DataFrame()
    degraded_exo.attrs["exogenous_degraded"] = True
    monkeypatch.setattr("backend.data.external_api.get_exogenous_data", lambda *a, **kw: degraded_exo.copy())

    at_deg = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=90)
    at_deg.run()
    assert len(at_deg.exception) == 0, f"Excepción en modo exógeno degradado: {at_deg.exception}"


def test_streamlit_app_cold_start_with_real_repository_csv(monkeypatch, tmp_path):
    """Simula el arranque en frío exacto de Streamlit Community Cloud copiando el CSV real del repositorio."""
    from streamlit.testing.v1 import AppTest

    empty_cloud_runtime = tmp_path / "cold_start_cloud_dir"
    monkeypatch.setenv("TAB_DATA_DIR", str(empty_cloud_runtime))
    monkeypatch.setenv("TAB_RUNTIME_DIR", str(tmp_path / "cold_runtime"))

    exo_dates = pd.date_range("2010-01-01", "2026-12-31", freq="D")
    fake_exo = pd.DataFrame(
        {"TPM": 5.0, "IPC": 0.3},
        index=pd.DatetimeIndex(exo_dates, name="Fecha"),
    )
    fake_exo.attrs["exogenous_degraded"] = False
    monkeypatch.setattr("backend.data.external_api.get_exogenous_data", lambda *a, **kw: fake_exo.copy())

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=120)
    at.run()

    assert (empty_cloud_runtime / "Tasa TAB UF 360 .csv").is_file()
    assert len(at.exception) == 0, f"Excepción en arranque en frío real: {at.exception}"
    assert len(at.error) == 0, f"Error en arranque en frío real: {[e.value for e in at.error]}"


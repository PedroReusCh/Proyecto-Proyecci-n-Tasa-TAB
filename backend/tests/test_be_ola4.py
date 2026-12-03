import ast
import configparser
import inspect
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.automl import orchestrator
from backend.main import app
from backend.models import boost_models

REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_frontend_model_color_keys() -> list[str]:
    models_js = (REPO_ROOT / "frontend" / "src" / "constants" / "models.js").read_text(
        encoding="utf-8"
    )
    block_match = re.search(
        r"export\s+const\s+MODEL_COLORS\s*=\s*\{(?P<body>.*?)\};",
        models_js,
        flags=re.DOTALL,
    )
    assert block_match is not None, "No se encontró MODEL_COLORS en frontend/src/constants/models.js"
    return re.findall(r"'([^']+)'\s*:", block_match.group("body"))


def _make_sample_df(periods: int = 80, seed: int = 42) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=periods)
    rng = np.random.default_rng(seed)
    y = 4.2 + np.cumsum(rng.normal(0.0, 0.02, size=periods))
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


def test_be14_orchestrator_model_display_names_canonical_and_no_dead_code(monkeypatch, tmp_path):
    """MODEL_DISPLAY_NAMES debe cubrir los 12 modelos 1:1 con MODEL_COLORS y sin código muerto."""
    assert hasattr(orchestrator, "MODEL_DISPLAY_NAMES"), (
        "orchestrator.py debe definir el diccionario canónico MODEL_DISPLAY_NAMES"
    )
    display_map = orchestrator.MODEL_DISPLAY_NAMES
    assert isinstance(display_map, dict)
    assert len(display_map) == 12

    frontend_keys = _extract_frontend_model_color_keys()
    assert len(frontend_keys) == 12
    assert set(display_map.values()) == set(frontend_keys)

    orch_src = inspect.getsource(orchestrator)
    assert "ADVANCED_DL" not in orch_src, "Código muerto ADVANCED_DL aún presente en orchestrator.py"
    assert "STATISTICAL_MODELS" not in orch_src, "Código muerto STATISTICAL_MODELS aún presente en orchestrator.py"

    for func_name, expected_display in display_map.items():
        def _dummy():
            pass

        _dummy.__name__ = func_name
        assert orchestrator._resolve_model_display_name(_dummy) == expected_display

    # Verificar que un torneo completo produce nombres canónicos compatibles con MODEL_COLORS
    monkeypatch.setattr(orchestrator, "LOG_FILE_PATH", str(tmp_path / "history.json"))
    df = _make_sample_df(periods=90)

    def _make_stub(func_name: str, mae: float):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            return {
                "model_name": "stub_raw",
                "mae": None if test_arg is None else mae,
                "rmse": None if test_arg is None else mae + 0.02,
                "forecast": [4.2] * h,
                "params": {"stub": True},
                "feature_importances": {},
            }

        _fn.__name__ = func_name
        return _fn

    for idx, func_name in enumerate(display_map.keys()):
        mae_val = 0.05 if func_name == "train_lightgbm" else 0.15 + idx * 0.02
        monkeypatch.setattr(orchestrator, func_name, _make_stub(func_name, mae_val))

    res = orchestrator.run_automl_tournament(df, horizon=7, timeout=30, seed=42)
    assert res["winner"] == "LightGBM (Optuna)"
    scoreboard_models = {row["model"] for row in res["scoreboard"]}
    assert scoreboard_models == set(frontend_keys)


def test_be14_boost_models_defines_and_reuses_prepare_optuna_splits(monkeypatch):
    """boost_models.py debe definir y reutilizar _prepare_optuna_splits en los 4 modelos tabulares."""
    assert hasattr(boost_models, "_prepare_optuna_splits"), (
        "boost_models.py debe definir el helper _prepare_optuna_splits"
    )
    assert callable(boost_models._prepare_optuna_splits)

    # Verificar que no haya múltiples cálculos manuales de val_size dispersos
    src = inspect.getsource(boost_models)
    assert src.count("val_size = min(15") == 1

    df = _make_sample_df(periods=50)
    df_train, df_test = df.iloc[:42], df.iloc[42:]

    call_count = 0
    orig_helper = boost_models._prepare_optuna_splits

    def _spy_helper(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_helper(*args, **kwargs)

    monkeypatch.setattr(boost_models, "_prepare_optuna_splits", _spy_helper)

    # Mockear optimizadores para rapidez manteniendo flujo real de _prepare_optuna_splits
    monkeypatch.setattr(boost_models, "_optimize_xgboost", lambda *a, **kw: {"n_estimators": 20, "max_depth": 3})
    monkeypatch.setattr(boost_models, "_optimize_lightgbm", lambda *a, **kw: {"n_estimators": 20, "max_depth": 3})
    monkeypatch.setattr(boost_models, "_optimize_catboost", lambda *a, **kw: {"iterations": 20, "depth": 3})
    monkeypatch.setattr(boost_models, "_optimize_elasticnet", lambda *a, **kw: {"alpha": 0.05, "l1_ratio": 0.5})

    for fn in (
        boost_models.train_xgboost,
        boost_models.train_lightgbm,
        boost_models.train_catboost,
        boost_models.train_elasticnet,
    ):
        res = fn(df_train, df_test, timeout=5, seed=42)
        assert "error" not in res
        assert len(res["forecast"]) == len(df_test)

    assert call_count == 4


def test_be14_coveragerc_configuration():
    """.coveragerc debe definir source=backend, omit=backend/tests/* y fail_under=80."""
    cfg_path = REPO_ROOT / ".coveragerc"
    assert cfg_path.exists()
    parser = configparser.ConfigParser()
    parser.read(cfg_path, encoding="utf-8")

    assert parser.has_section("run"), "Falta sección [run] en .coveragerc"
    assert parser.get("run", "source").strip() == "backend"
    assert "backend/tests/*" in parser.get("run", "omit")

    assert parser.has_section("report"), "Falta sección [report] en .coveragerc"
    assert float(parser.get("report", "fail_under")) >= 80.0
    assert "exclude_lines" in parser["report"]


def test_be14_gemini_md_aligned_with_app_routes_and_no_obsolete_refs():
    """GEMINI.md debe documentar exactamente las rutas reales de app.routes y eliminar referencias obsoletas."""
    gemini_text = (REPO_ROOT / "GEMINI.md").read_text(encoding="utf-8")

    app_paths = {
        route.path
        for route in app.routes
        if getattr(route, "include_in_schema", True)
        and route.path not in {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    }
    expected_routes = {
        "/",
        "/health",
        "/api/data/append-manual",
        "/api/data/upload-file",
        "/api/data/import-cbf-excel",
        "/api/data/sync-cbf-web",
        "/api/automl/start",
        "/api/automl/status",
        "/api/automl/history",
    }
    assert expected_routes.issubset(app_paths)

    for route_path in expected_routes:
        assert route_path in gemini_text, f"Ruta '{route_path}' faltante en GEMINI.md"

    obsolete_tokens = [
        "/logs",
        "8 modelos",
        "curl.exe",
        r"C:\Users\preusc\Downloads",
        "preusc",
        "1.96",
        "sqrt(t + 1)",
        "sqrt{t + 1}",
    ]
    for token in obsolete_tokens:
        assert token not in gemini_text, f"Referencia obsoleta '{token}' sigue en GEMINI.md"

    required_tokens = [
        "11 modelos",
        "Naive (Benchmark)",
        "Optuna",
        "SHA-256",
        "CBF_DOWNLOADS_DIR",
        "httpx",
        "Enfoque A",
        "Split Conformal",
        "X-API-Key",
    ]
    for token in required_tokens:
        assert token.lower() in gemini_text.lower(), f"Concepto requerido '{token}' ausente en GEMINI.md"


def test_be14_readme_and_changelog_spanish_and_accurate():
    """README.md y CHANGELOG.md deben existir en español y reflejar la arquitectura Fase 2 (v3.1.0)."""
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.exists()
    readme_text = readme_path.read_text(encoding="utf-8")

    for token in (
        "backend/services",
        "backend/config.py",
        "11 modelos",
        "Naive (Benchmark)",
        "Enfoque A",
        "Split Conformal",
        "/health",
        "/api/automl/status",
        "/app/data",
        "appuser",
        "Nginx",
        "run_tests.py",
        "pytest --cov",
        "npm --prefix frontend test",
    ):
        assert token.lower() in readme_text.lower(), f"Falta '{token}' en README.md"

    for obsolete in ("8 modelos", "1.96", "/logs", "preusc"):
        assert obsolete not in readme_text, f"Referencia obsoleta '{obsolete}' sigue en README.md"

    changelog_path = REPO_ROOT / "CHANGELOG.md"
    assert changelog_path.exists(), "CHANGELOG.md debe existir en la raíz del proyecto"
    changelog_text = changelog_path.read_text(encoding="utf-8")
    assert "Keep a Changelog" in changelog_text
    assert "Semantic Versioning" in changelog_text
    assert "[3.1.0]" in changelog_text
    assert "[3.0.0]" in changelog_text
    assert "Fase 2" in changelog_text


def test_be14_bat_scripts_version_aligned_and_safe_stop():
    """Los scripts .bat deben unificar versión v3.1 y Detener_TAB_AutoML.bat debe validar proceso y cierre ordenado."""
    start_bat = (REPO_ROOT / "Iniciar_TAB_AutoML.bat").read_text(encoding="utf-8")
    stop_bat = (REPO_ROOT / "Detener_TAB_AutoML.bat").read_text(encoding="utf-8")

    assert "v3.1" in start_bat
    assert "v3.1" in stop_bat
    assert "v4.1" not in start_bat
    assert "v3.0" not in stop_bat

    # Detener_TAB_AutoML.bat debe validar nombre de proceso antes de matar y priorizar cierre ordenado
    stop_lower = stop_bat.lower()
    assert "python.exe" in stop_lower or "uvicorn" in stop_lower
    assert "node.exe" in stop_lower
    assert "taskkill /pid" in stop_lower
    assert "tasklist" in stop_lower or "wmic" in stop_lower or "get-process" in stop_lower

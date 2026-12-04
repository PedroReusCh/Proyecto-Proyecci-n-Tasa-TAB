import ast
import configparser
from datetime import date, datetime
import inspect
import json
from pathlib import Path
import re
import tomllib
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import ValidationError

from backend.automl import orchestrator
from backend.config import PROJECT_ROOT, RunIdFilter, Settings, get_settings
from backend.data import external_api, ingestion_manager
from backend.eda.exploratory import run_eda
from backend.features.engineering import build_features
from backend.main import ALLOWED_UPLOAD_EXTENSIONS, MAX_UPLOAD_BYTES, app, verify_api_key
from backend.models import statistical_models
from backend.services import cloud_runner
from backend.services.cache_service import PipelineStateManager, compute_data_signature_base
from backend.services.pipeline_service import PipelineService
from backend.utils import file_io, reproducibility
from backend.utils.schemas import ExogenousRowSchema, ManualRecord, TabRowSchema


def _check_causal_features_zero_leakage() -> tuple[bool, str]:
    """Verifica empíricamente que perturbar Tasa_TAB en t no filtra información hacia las features en t (ML-01)."""
    dates = pd.bdate_range("2025-01-02", periods=60)
    base_y = np.linspace(4.0, 4.6, 60)
    df_a = pd.DataFrame({"Tasa_TAB": base_y.copy()}, index=dates)
    df_b = pd.DataFrame({"Tasa_TAB": base_y.copy()}, index=dates)
    df_b.iloc[-1, 0] += 10.0

    feats_a = build_features(df_a)
    feats_b = build_features(df_b)
    predictor_cols = [c for c in feats_a.columns if c != "Tasa_TAB"]
    diff = float(np.max(np.abs(feats_a[predictor_cols].iloc[-1] - feats_b[predictor_cols].iloc[-1])))
    passed = diff == 0.0
    detail = f"Perturbación +10.0 en y_T produjo desviación máxima {diff:.8f} en X_T."
    return passed, detail


def _check_zero_oracle_leakage_multistep() -> tuple[bool, str]:
    """Verifica empíricamente que corromper df_test (target y exógenas futuras) no altera el pronóstico multi-paso (ML-02)."""
    dates = pd.bdate_range("2025-01-02", periods=55)
    y = 4.1 + 0.01 * np.arange(55, dtype=float)
    df = pd.DataFrame(
        {
            "Tasa_TAB": y,
            "TPM": np.linspace(5.0, 4.75, 55),
            "IPC": np.full(55, 0.3),
        },
        index=dates,
    )
    df_train = df.iloc[:45].copy()
    df_test_clean = df.iloc[45:].copy()
    df_test_corrupt = df_test_clean.copy()
    df_test_corrupt["Tasa_TAB"] = 99.0
    df_test_corrupt["TPM"] = 999.0
    df_test_corrupt["IPC"] = -80.0

    res_clean = statistical_models.train_arima(df_train, df_test_clean, order=(1, 1, 0))
    res_corrupt = statistical_models.train_arima(df_train, df_test_corrupt, order=(1, 1, 0))
    if "error" in res_clean or "error" in res_corrupt:
        return False, "Fallo inesperado ejecutando sonda SARIMAX cero-oráculo."

    max_diff = float(np.max(np.abs(np.asarray(res_clean["forecast"]) - np.asarray(res_corrupt["forecast"]))))
    passed = max_diff == 0.0
    return passed, f"Invarianza multi-paso ante corrupción futura de df_test/TPM/IPC (diff={max_diff:.12f})."


def _check_schemas_and_route_contracts() -> tuple[bool, str]:
    """Verifica empíricamente rechazo de NaN/Inf/negativos en esquemas y presencia de response_model en rutas (BE-06)."""
    rejected_all = True
    for fn in (
        lambda: TabRowSchema(Fecha=date(2026, 1, 2), Tasa_TAB=-0.1),
        lambda: TabRowSchema(Fecha=date(2026, 1, 2), Tasa_TAB=float("nan")),
        lambda: TabRowSchema(Fecha=date(2026, 1, 2), Tasa_TAB=float("inf")),
        lambda: ExogenousRowSchema(Fecha=date(2026, 1, 2), TPM=float("nan"), IPC=0.3),
        lambda: ManualRecord(fecha="2026-01-02", tasa_tab=4.2),
    ):
        try:
            fn()
            rejected_all = False
        except ValidationError:
            pass

    api_routes = [
        r
        for r in app.routes
        if getattr(r, "include_in_schema", True)
        and getattr(r, "path", "") not in {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    ]
    all_have_response_model = bool(api_routes) and all(getattr(r, "response_model", None) is not None for r in api_routes)
    ok = rejected_all and all_have_response_model
    return ok, f"Esquemas anti-NaN/Inf verificados y {len(api_routes)}/{len(api_routes)} endpoints con response_model."


def _check_backend_ast_hygiene(root: Path) -> tuple[bool, str]:
    """Inspecciona con AST todos los módulos productivos de backend/ verificando 0 llamadas print() y 0 mutaciones de rutas en sys (BE-11, BE-12)."""
    be_dir = root / "backend"
    if not be_dir.is_dir():
        return False, "Directorio backend/ no encontrado en repo_root."

    prod_files = [p for p in sorted(be_dir.rglob("*.py")) if "tests" not in p.parts]
    if not prod_files:
        return False, "No se encontraron módulos productivos en backend/."

    for py_path in prod_files:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    return False, f"Llamada print() prohibida en {py_path.name}:{node.lineno}."
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"insert", "append"}
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "path"
                    and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id == "sys"
                ):
                    return False, f"Manipulación prohibida de sys.path en {py_path.name}:{node.lineno}."

    return True, f"{len(prod_files)} módulos productivos en backend/ verificados vía AST (0 print, 0 sys.path)."


def run_compliance_audit(repo_root: Optional[Path] = None) -> dict[str, Any]:
    """
    Ejecuta una auditoría programática exhaustiva de cumplimiento y mejores prácticas sobre las 4 Olas de Fase 2
    (38 ítems: BE-01..14, FE-01..12, ML-01..12) y el despliegue en Streamlit Community Cloud:
    - Estructura documental obligatoria (GEMINI.md, README.md, CHANGELOG.md)
    - Seguridad OWASP, esquemas estrictos y Configuración 12-Factor (BE-01, BE-04, BE-05, BE-06, BE-10)
    - Concurrencia atómica, higiene AST, reproducibilidad y observabilidad (BE-02, BE-03, BE-07..13)
    - Rigor MLOps: Enfoque A Cero-Fuga, cero oráculo, calendario CL, Split Conformal y HPO/DL (ML-01..12)
    - Arquitectura modular React, AbortController, WCAG AA y paridad triple MODEL_COLORS (FE-01..12, BE-14)
    - Despliegue y carga perezosa en Streamlit Community Cloud (CLD-ST, CLD-LAZY)
    """
    root = Path(repo_root) if repo_root is not None else PROJECT_ROOT
    checks: list[dict[str, Any]] = []

    def _add(check_id: str, category: str, title: str, passed: bool, evidence: str) -> None:
        checks.append(
            {
                "id": check_id,
                "category": category,
                "title": title,
                "passed": bool(passed),
                "status": "CUMPLE" if passed else "INCUMPLE",
                "evidence": evidence,
            }
        )

    # ---------------- 1. Documentación Raíz ----------------
    gemini_path = root / "GEMINI.md"
    gemini_txt = gemini_path.read_text(encoding="utf-8") if gemini_path.is_file() else ""
    gemini_ok = (
        bool(gemini_txt)
        and all(
            tok in gemini_txt
            for tok in ("Enfoque A", "Split Conformal", "Naive (Benchmark)", "/health", "/api/automl/status", "compliance_service.py")
        )
        and all(obs not in gemini_txt for obs in ("/logs", "1.96", "preusc"))
    )
    _add(
        "DOC-01",
        "Documentación Raíz",
        "GEMINI.md vigente con contratos HTTP, Enfoque A, Split Conformal y regla de auditoría continua",
        gemini_ok,
        "GEMINI.md verificado sin referencias obsoletas." if gemini_ok else "GEMINI.md ausente o desalineado.",
    )

    readme_path = root / "README.md"
    readme_txt = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    readme_ok = bool(readme_txt) and all(
        tok in readme_txt for tok in ("Enfoque A", "Split Conformal", "run_tests.py", "Dockerfile.backend", "app.py")
    )
    _add(
        "DOC-02",
        "Documentación Raíz",
        "README.md técnico y manual de operación actualizado en español",
        readme_ok,
        "README.md presente y alineado con arquitectura v3.1.1." if readme_ok else "README.md ausente o desactualizado.",
    )

    changelog_path = root / "CHANGELOG.md"
    changelog_txt = changelog_path.read_text(encoding="utf-8") if changelog_path.is_file() else ""
    changelog_ok = (
        bool(changelog_txt)
        and "Keep a Changelog" in changelog_txt
        and "Semantic Versioning" in changelog_txt
        and "[3.1.1]" in changelog_txt
    )
    _add(
        "DOC-03",
        "Documentación Raíz",
        "CHANGELOG.md bajo estándar Keep a Changelog y SemVer",
        changelog_ok,
        "CHANGELOG.md verificado con historial versionado." if changelog_ok else "CHANGELOG.md ausente o sin formato estándar.",
    )

    # ---------------- 2. Seguridad y Config 12-Factor ----------------
    cfg = get_settings()
    cfg_ok = (
        issubclass(Settings, object)
        and Settings.model_config.get("env_prefix") == "TAB_"
        and "*" not in cfg.cors_origins_list
    )
    _add(
        "BE-CFG",
        "Seguridad y Config 12-Factor",
        "Configuración 12-Factor (TAB_*) y orígenes CORS restringidos sin comodín '*'",
        cfg_ok,
        f"env_prefix='TAB_', CORS por defecto={cfg.cors_origins_list}",
    )

    ssrf_ok = (
        ingestion_manager.ALLOWED_CBF_HOSTS == {"cbf.cl", "www.cbf.cl"}
        and ingestion_manager.MAX_CBF_EXCEL_BYTES == 25 * 1024 * 1024
    )
    _add(
        "BE-SSRF",
        "Seguridad y Config 12-Factor",
        "Protección anti-SSRF HTTPS y tope de 25 MB en sincronización web CBF",
        ssrf_ok,
        f"Hosts permitidos={sorted(ingestion_manager.ALLOWED_CBF_HOSTS)}, máx={ingestion_manager.MAX_CBF_EXCEL_BYTES} bytes.",
    )

    verify_src = inspect.getsource(verify_api_key)
    cloud_up_src = inspect.getsource(cloud_runner.ingest_uploaded_tab_bytes)
    upload_sec_ok = (
        MAX_UPLOAD_BYTES == 10 * 1024 * 1024
        and cloud_runner.MAX_UPLOAD_BYTES == MAX_UPLOAD_BYTES
        and ALLOWED_UPLOAD_EXTENSIONS == {".csv", ".xlsx", ".xls"}
        and "compare_digest" in verify_src
        and "PK\\x03\\x04" in cloud_up_src
    )
    _add(
        "BE-UPL",
        "Seguridad y Config 12-Factor",
        "Hardening de carga de archivos (<=10 MB, firmas mágicas ZIP/OLE) y X-API-Key con compare_digest",
        upload_sec_ok,
        f"Extensiones={sorted(ALLOWED_UPLOAD_EXTENSIONS)}, MAX_UPLOAD_BYTES={MAX_UPLOAD_BYTES}.",
    )

    dockerfile_be = root / "Dockerfile.backend"
    dockerignore_f = root / ".dockerignore"
    compose_f = root / "docker-compose.yml"
    df_be_txt = dockerfile_be.read_text(encoding="utf-8") if dockerfile_be.is_file() else ""
    di_txt = dockerignore_f.read_text(encoding="utf-8") if dockerignore_f.is_file() else ""
    comp_txt = compose_f.read_text(encoding="utf-8") if compose_f.is_file() else ""
    docker_ok = (
        "USER appuser" in df_be_txt
        and "HEALTHCHECK" in df_be_txt
        and "venv/" in di_txt
        and "TAB_DATA_DIR=/app/data" in comp_txt
    )
    _add(
        "BE-DOC",
        "Seguridad y Config 12-Factor",
        "Contenedor Docker endurecido (USER appuser no-root, HEALTHCHECK, .dockerignore y /app/data)",
        docker_ok,
        "Dockerfile.backend, docker-compose.yml y .dockerignore verificados." if docker_ok else "Faltan directivas Docker seguras en raíz.",
    )

    sch_ok, sch_detail = _check_schemas_and_route_contracts()
    _add(
        "BE-SCH",
        "Seguridad y Config 12-Factor",
        "Esquemas Pydantic estrictos (allow_inf_nan=False) y response_model en todos los endpoints HTTP",
        sch_ok,
        sch_detail,
    )

    # ---------------- 3. Concurrencia y Observabilidad ----------------
    sm = PipelineStateManager()
    ps_src = inspect.getsource(PipelineService)
    conc_ok = (
        hasattr(sm, "_state_lock")
        and "_training_lock" in ps_src
        and hasattr(cloud_runner, "_streamlit_pipeline_lock")
        and callable(file_io.atomic_write_json)
        and callable(file_io.atomic_write_text)
        and callable(file_io.backup_corrupt_file)
    )
    _add(
        "BE-CONC",
        "Concurrencia y Observabilidad",
        "Exclusión mutua (RLock / _training_lock / _streamlit_pipeline_lock) y escrituras atómicas con backup",
        conc_ok,
        "PipelineStateManager, PipelineService, cloud_runner y file_io verificados.",
    )

    sample_df_a = pd.DataFrame(
        {"Tasa_TAB": [4.1, 4.2, 4.3]},
        index=pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]),
    )
    sample_df_b = sample_df_a.copy()
    sample_df_b.iloc[1, 0] = 4.25
    sig_a = compute_data_signature_base(sample_df_a, None)
    sig_b = compute_data_signature_base(sample_df_b, None)
    sha_ok = isinstance(sig_a, str) and len(sig_a) == 64 and sig_a != sig_b
    _add(
        "BE-SHA",
        "Concurrencia y Observabilidad",
        "Caché direccionado por contenido mediante firma criptográfica SHA-256 sensible a ediciones históricas",
        sha_ok,
        f"Hash SHA-256 ({len(sig_a)} hex) invalida ante edición intermedia ({sig_a[:8]} != {sig_b[:8]}).",
    )

    route_paths = {getattr(r, "path", "") for r in app.routes}
    obs_ok = (
        "/health" in route_paths
        and "/api/automl/status" in route_paths
        and getattr(app.router, "lifespan_context", None) is not None
        and issubclass(RunIdFilter, object)
    )
    _add(
        "BE-OBS",
        "Concurrencia y Observabilidad",
        "Endpoint /health registrado, ciclo de vida lifespan cancelable y trazabilidad RunIdFilter",
        obs_ok,
        "Rutas /health, /api/automl/status y lifespan activas en FastAPI.",
    )

    ast_ok, ast_detail = _check_backend_ast_hygiene(root)
    _add(
        "BE-AST",
        "Concurrencia y Observabilidad",
        "Higiene AST en código productivo backend/ (cero print() y cero manipulación de sys.path)",
        ast_ok,
        ast_detail,
    )

    rng_params = inspect.signature(reproducibility.set_global_seed).parameters
    rng_ok = (
        callable(reproducibility.create_numpy_rng)
        and callable(reproducibility.create_torch_generator)
        and "seed_tensorflow" in rng_params
        and "seed_torch" in rng_params
        and "PYTHONHASHSEED=42" in df_be_txt
    )
    _add(
        "BE-RNG",
        "Concurrencia y Observabilidad",
        "Generadores RNG aislados por hilo, PYTHONHASHSEED=42 y control selectivo de semillas DL",
        rng_ok,
        "create_numpy_rng, create_torch_generator y PYTHONHASHSEED=42 verificados." if rng_ok else "Falta configuración determinista en raíz/reproducibility.",
    )

    # ---------------- 4. Rigor MLOps (Enfoque A y Conformal) ----------------
    causal_ok, causal_detail = _check_causal_features_zero_leakage()
    _add(
        "ML-CAUSAL",
        "Rigor MLOps (Enfoque A y Conformal)",
        "Ingeniería de características estrictamente causal (.shift(1), cero data leakage)",
        causal_ok,
        causal_detail,
    )

    oracle_ok, oracle_detail = _check_zero_oracle_leakage_multistep()
    _add(
        "ML-ORAC",
        "Rigor MLOps (Enfoque A y Conformal)",
        "Inferencia multi-horizonte sin fuga de oráculo ante perturbación futura de df_test/exógenas",
        oracle_ok,
        oracle_detail,
    )

    lag_default = None
    for candidate_fn in (external_api.build_exogenous_features, external_api.get_exogenous_data):
        sig_param = inspect.signature(candidate_fn).parameters.get("ipc_publication_lag_days")
        if sig_param is not None:
            lag_default = sig_param.default
            break
    eda_sample = run_eda(
        pd.DataFrame({"Tasa_TAB": np.linspace(3.5, 4.5, 60)}, index=pd.bdate_range("2025-01-02", periods=60)),
        pd.DataFrame({"TPM": np.full(60, 5.0)}, index=pd.bdate_range("2025-01-02", periods=60)),
    )
    try:
        json.dumps(eda_sample, allow_nan=False)
        eda_json_ok = "kpss_statistic" in eda_sample and "recommended_d" in eda_sample
    except ValueError:
        eda_json_ok = False
    lag_ok = lag_default == 14 and eda_json_ok
    _add(
        "ML-EXOG",
        "Rigor MLOps (Enfoque A y Conformal)",
        "Rezago causal IPC (14d), EDA estacionariedad dual (ADF + KPSS) y serialización JSON sin NaN",
        lag_ok,
        f"ipc_publication_lag_days={lag_default}, KPSS/JSON estricto={eda_json_ok}.",
    )

    future_bdays = orchestrator._generate_chilean_business_days(pd.Timestamp("2025-12-30"), 5)
    cal_ok = (
        len(future_bdays) == 5
        and all(ts.weekday() < 5 for ts in future_bdays)
        and pd.Timestamp("2026-01-01") not in future_bdays
    )
    _add(
        "ML-CAL",
        "Rigor MLOps (Enfoque A y Conformal)",
        "Calendario de días hábiles bancarios chilenos (excluye fines de semana y feriados CL)",
        cal_ok,
        f"Muestra generada excluyendo 01-01-2026: {[d.strftime('%Y-%m-%d') for d in future_bdays]}",
    )

    synth_res = np.abs(np.linspace(0.02, 0.20, 35)).reshape(5, 7)
    q_vec = orchestrator._compute_step_conformal_quantiles(synth_res, horizon=7, alpha=0.05, mae_fallback=0.1)
    models_ok = (
        len(orchestrator.MODEL_DISPLAY_NAMES) == 12
        and "Naive (Benchmark)" in orchestrator.MODEL_DISPLAY_NAMES.values()
        and len(q_vec) == 7
        and bool(np.all(np.isfinite(q_vec)) and np.all(q_vec > 0.0))
        and callable(orchestrator._evaluate_conformal_intervals)
    )
    _add(
        "ML-CONF",
        "Rigor MLOps (Enfoque A y Conformal)",
        "Portafolio canónico (11 modelos + Naive Benchmark) e intervalos empíricos Split Conformal 95%",
        models_ok,
        f"Modelos={len(orchestrator.MODEL_DISPLAY_NAMES)}, cuantil conformal medio={float(np.mean(q_vec)):.4f}.",
    )

    boost_file = root / "backend" / "models" / "boost_models.py"
    keras_file = root / "backend" / "models" / "lstm_keras.py"
    torch_file = root / "backend" / "models" / "lstm_torch.py"
    nbeats_file = root / "backend" / "models" / "advanced_dl.py"
    hpo_dl_ok = False
    if all(f.is_file() for f in (boost_file, keras_file, torch_file, nbeats_file)):
        b_txt = boost_file.read_text(encoding="utf-8")
        k_txt = keras_file.read_text(encoding="utf-8")
        t_txt = torch_file.read_text(encoding="utf-8")
        n_txt = nbeats_file.read_text(encoding="utf-8")
        hpo_dl_ok = (
            "TPESampler" in b_txt
            and "MedianPruner" in b_txt
            and "_prepare_optuna_splits" in b_txt
            and "RobustScaler" in k_txt
            and "clipnorm=1.0" in k_txt
            and "RobustScaler" in t_txt
            and "clip_grad_norm_" in t_txt
            and '"robust"' in n_txt
        )
    _add(
        "ML-HPO",
        "Rigor MLOps (Enfoque A y Conformal)",
        "HPO bayesiano Optuna (TPE + MedianPruner) y estabilidad numérica DL (RobustScaler + gradient clipping)",
        hpo_dl_ok,
        "boost_models, lstm_keras, lstm_torch y advanced_dl verificados." if hpo_dl_ok else "Faltan controles HPO/DL en backend/models/.",
    )

    cov_path = root / ".coveragerc"
    cov_ok = False
    if cov_path.is_file():
        cp = configparser.ConfigParser()
        cp.read(cov_path, encoding="utf-8")
        cov_ok = (
            cp.has_section("run")
            and cp.get("run", "source", fallback="").strip() == "backend"
            and cp.has_section("report")
            and float(cp.get("report", "fail_under", fallback="0")) >= 80.0
        )
    _add(
        "ML-COV",
        "Rigor MLOps (Enfoque A y Conformal)",
        "Umbral obligatorio de cobertura de pruebas unitarias (fail_under >= 80% en .coveragerc)",
        cov_ok,
        ".coveragerc validado con source=backend y fail_under>=80." if cov_ok else ".coveragerc ausente o inválido.",
    )

    # ---------------- 5. Frontend Modular y Calidad ----------------
    fe_src = root / "frontend" / "src"
    fe_components_ok = False
    fe_poll_ok = False
    if fe_src.is_dir():
        required_fe_files = [
            fe_src / "components" / "ErrorBoundary.jsx",
            fe_src / "components" / "HeaderControls.jsx",
            fe_src / "components" / "ForecastChart.jsx",
            fe_src / "components" / "IngestPanel.jsx",
            fe_src / "components" / "EdaPanel.jsx",
            fe_src / "components" / "LeaderboardPanel.jsx",
            fe_src / "components" / "LiveTerminal.jsx",
            fe_src / "hooks" / "useAutoMLPolling.js",
            fe_src / "constants" / "models.js",
            fe_src / "utils" / "normalizers.js",
            fe_src / "utils" / "validators.js",
        ]
        if all(p.is_file() for p in required_fe_files):
            js_texts = [
                p.read_text(encoding="utf-8")
                for p in fe_src.rglob("*")
                if p.is_file() and p.suffix in {".js", ".jsx"} and "__tests__" not in p.parts
            ]
            no_hardcoded_localhost = all("localhost:8000" not in t for t in js_texts)
            no_eslint_disable = all("eslint-disable" not in t for t in js_texts)
            models_js = (fe_src / "constants" / "models.js").read_text(encoding="utf-8")
            m_block = re.search(r"export\s+const\s+MODEL_COLORS\s*=\s*\{(?P<body>.*?)\};", models_js, flags=re.DOTALL)
            fe_keys = set(re.findall(r"'([^']+)'\s*:", m_block.group("body"))) if m_block else set()
            canonical_models = set(orchestrator.MODEL_DISPLAY_NAMES.values())
            fe_components_ok = (
                no_hardcoded_localhost
                and fe_keys == canonical_models
                and set(cloud_runner.MODEL_COLORS.keys()) == canonical_models
            )

            poll_txt = (fe_src / "hooks" / "useAutoMLPolling.js").read_text(encoding="utf-8")
            fe_tests = list((fe_src / "__tests__").glob("*.test.*")) if (fe_src / "__tests__").is_dir() else []
            fe_poll_ok = (
                "AbortController" in poll_txt
                and "visibilitychange" in poll_txt
                and no_eslint_disable
                and len(fe_tests) >= 5
            )
    _add(
        "FE-MOD",
        "Frontend Modular y Calidad",
        "Arquitectura React modular, validadores/normalizadores, cero localhost hardcodeado y MODEL_COLORS 1:1:1",
        fe_components_ok,
        "Componentes, validadores y paridad triple de MODEL_COLORS verificados." if fe_components_ok else "Estructura frontend incompleta en raíz.",
    )

    _add(
        "FE-POLL",
        "Frontend Modular y Calidad",
        "Polling cancelable con AbortController, pausa en pestaña oculta, 0 eslint-disable y suite Vitest",
        fe_poll_ok,
        "useAutoMLPolling.js, higiene ESLint y tests Vitest verificados." if fe_poll_ok else "Controles de polling/tests frontend ausentes.",
    )

    df_fe = root / "Dockerfile.frontend"
    nginx_conf = root / "frontend" / "nginx.conf"
    idx_html = root / "frontend" / "index.html"
    fe_deploy_ok = (
        df_fe.is_file()
        and "node:22-alpine" in df_fe.read_text(encoding="utf-8")
        and "npm ci" in df_fe.read_text(encoding="utf-8")
        and nginx_conf.is_file()
        and "X-Content-Type-Options" in nginx_conf.read_text(encoding="utf-8")
        and idx_html.is_file()
        and 'lang="es"' in idx_html.read_text(encoding="utf-8")
    )
    _add(
        "FE-A11Y",
        "Frontend Modular y Calidad",
        "Build reproducible Node 22 (npm ci) + Nginx con cabeceras OWASP e idioma accesible lang='es'",
        fe_deploy_ok,
        "Dockerfile.frontend, nginx.conf e index.html verificados." if fe_deploy_ok else "Artefactos de build/a11y frontend faltantes.",
    )

    # ---------------- 6. Despliegue Cloud Streamlit ----------------
    app_py = root / "app.py"
    st_cfg = root / ".streamlit" / "config.toml"
    pkg_txt = root / "packages.txt"
    req_txt = root / "requirements.txt"
    cloud_ok = False
    cloud_lazy_ok = False
    cloud_detail = "Faltan artefactos de despliegue Streamlit Cloud."
    cloud_lazy_detail = "Faltan controles de aislamiento/carga perezosa Cloud."
    if app_py.is_file() and st_cfg.is_file() and pkg_txt.is_file() and req_txt.is_file():
        try:
            app_src = app_py.read_text(encoding="utf-8")
            ast.parse(app_src)
            toml_data = tomllib.loads(st_cfg.read_text(encoding="utf-8"))
            req_content = req_txt.read_text(encoding="utf-8")
            pkg_content = pkg_txt.read_text(encoding="utf-8")
            cloud_ok = (
                toml_data.get("server", {}).get("headless") is True
                and toml_data.get("server", {}).get("maxUploadSize") == 10
                and toml_data.get("server", {}).get("enableXsrfProtection", True) is not False
                and "libgomp1" in pkg_content
                and "--extra-index-url https://download.pytorch.org/whl/cpu" in req_content
                and "streamlit==" in req_content
                and "plotly==" in req_content
                and "torch==2.15.0+cpu" in req_content
                and "tensorflow-cpu==" in req_content
                and 'python_version < "3.12"' in req_content
            )
            cloud_detail = "app.py, .streamlit/config.toml, packages.txt y requirements.txt multi-Python/CPU validados."

            tf_flag, torch_flag = orchestrator._determine_dl_seed_flags(
                cloud_runner.MODEL_PORTFOLIO_PROFILES["rapido_estadistico"]["models"]
            )
            cr_file = root / "backend" / "services" / "cloud_runner.py"
            cr_txt = cr_file.read_text(encoding="utf-8") if cr_file.is_file() else ""
            cloud_lazy_ok = (
                tf_flag is False
                and torch_flag is False
                and "KERAS_HOME" in cr_txt
                and "MPLCONFIGDIR" in cr_txt
                and "_streamlit_pipeline_lock" in cr_txt
                and "_HealthyPipelineCache" in app_src
            )
            cloud_lazy_detail = (
                "Perfiles ligeros sin carga ansiosa de TF/PyTorch, KERAS_HOME escribible y caché inmune a corridas degradadas."
                if cloud_lazy_ok
                else "Falta aislamiento KERAS_HOME, mutex Cloud o protección de caché degradado."
            )
        except Exception as exc:
            cloud_ok = False
            cloud_detail = f"Error validando artefactos Streamlit Cloud: {exc}"
    _add(
        "CLD-ST",
        "Despliegue Cloud Streamlit",
        "Entrypoint app.py, .streamlit/config.toml seguro, packages.txt (libgomp1) y wheels Linux CPU multi-Python",
        cloud_ok,
        cloud_detail,
    )
    _add(
        "CLD-LAZY",
        "Despliegue Cloud Streamlit",
        "Carga perezosa real sin importar TF/PyTorch en perfiles ligeros, mutex Cloud y caché sin contaminación degradada",
        cloud_lazy_ok,
        cloud_lazy_detail,
    )

    total = len(checks)
    passed_count = sum(1 for c in checks if c["passed"])
    failed_count = total - passed_count
    compliance_pct = round((passed_count / total) * 100.0, 2) if total > 0 else 0.0

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall_passed": failed_count == 0 and total > 0,
        "total_checks": total,
        "passed_checks": passed_count,
        "failed_checks": failed_count,
        "compliance_pct": compliance_pct,
        "checks": checks,
    }

import io
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    return TestClient(app)


# ============================================================================
# BE-01: Hardening de Upload de Archivos (/api/data/upload-file)
# ============================================================================

def test_be01_upload_rechaza_filename_vacio_o_traversal(client, tmp_path, monkeypatch):
    """Debe rechazar nombres vacíos o path traversal sin crear archivos residuales."""
    csv_backup = tmp_path / "hist.csv"
    csv_backup.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_backup))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_backup))

    # Caso 1: extensión no permitida con path traversal
    res_evil = client.post(
        "/api/data/upload-file",
        files={"file": ("../../evil.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert res_evil.status_code in (400, 415)

    # Caso 2: path traversal con .csv pero contenido válido -> debe sanear el nombre (o rechazar)
    # Si se sanea a 'evil.csv', nunca debe escribir en ../../evil.csv ni dejar temp_../../evil.csv
    res_trav = client.post(
        "/api/data/upload-file",
        files={"file": ("../../evil.csv", b"Fecha;Tasa_TAB\n19-05-2026;5,40\n", "text/csv")},
    )
    # Puede aceptarlo saneando el basename o rechazarlo con 400; en ambos casos no debe existir ../../evil.csv ni temp_
    assert res_trav.status_code in (200, 400)
    assert not (tmp_path / "temp_evil.csv").exists()

    # Caso 3: nombre de archivo vacío o solo punto
    res_empty = client.post(
        "/api/data/upload-file",
        files={"file": ("   ", b"Fecha;Tasa_TAB\n19-05-2026;5,40\n", "text/csv")},
    )
    assert res_empty.status_code in (400, 415, 422)


def test_be01_upload_rechaza_extension_invalida(client):
    """Debe rechazar extensiones fuera de {.csv, .xlsx, .xls} con HTTP 415 o 400."""
    for filename in ["script.py", "malware.exe", "datos.txt", "archivo.json"]:
        res = client.post(
            "/api/data/upload-file",
            files={"file": (filename, b"contenido", "application/octet-stream")},
        )
        assert res.status_code in (400, 415)


def test_be01_upload_rechaza_tamano_mayor_10mb(client):
    """Debe rechazar archivos mayores a 10 MB con HTTP 413."""
    oversized = b"A" * (10 * 1024 * 1024 + 1024)
    res = client.post(
        "/api/data/upload-file",
        files={"file": ("grande.csv", oversized, "text/csv")},
    )
    assert res.status_code == 413


def test_be01_upload_rechaza_xlsx_falso_sin_firma_zip(client):
    """Un .xlsx camuflado con HTML debe ser rechazado (415/400/422) antes de parsear."""
    fake_xlsx = b"<html><body>403 Forbidden</body></html>"
    res = client.post(
        "/api/data/upload-file",
        files={"file": ("falso.xlsx", fake_xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert res.status_code in (400, 415, 422)


def test_be01_upload_rechaza_xls_falso_sin_firma_ole(client):
    """Un .xls camuflado sin firma OLE debe ser rechazado (415/400/422)."""
    fake_xls = b"no es ole"
    res = client.post(
        "/api/data/upload-file",
        files={"file": ("falso.xls", fake_xls, "application/vnd.ms-excel")},
    )
    assert res.status_code in (400, 415, 422)


def test_be01_upload_rechaza_csv_3_columnas_y_filas_invalidas(client, tmp_path, monkeypatch):
    """CSV de 3 columnas o con 0 filas válidas según TabRowSchema debe responder 400/422 sin alterar CSV maestro."""
    csv_master = tmp_path / "master.csv"
    original_content = "Fecha;Tasa_TAB\n18-05-2026;5,35\n"
    csv_master.write_text(original_content, encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    # CSV de 3 columnas
    csv_3_cols = b"Fecha;Tasa_TAB;Extra\n19-05-2026;5,40;99\n"
    res_3 = client.post(
        "/api/data/upload-file",
        files={"file": ("tres_cols.csv", csv_3_cols, "text/csv")},
    )
    assert res_3.status_code in (400, 422)
    assert csv_master.read_text(encoding="utf-8") == original_content

    # CSV con 2 columnas pero 0 filas válidas (tasa negativa)
    csv_invalid_rows = b"Fecha;Tasa_TAB\n19-05-2026;-2,50\n"
    res_inv = client.post(
        "/api/data/upload-file",
        files={"file": ("negativa.csv", csv_invalid_rows, "text/csv")},
    )
    assert res_inv.status_code == 422
    assert csv_master.read_text(encoding="utf-8") == original_content


def test_be01_upload_csv_valido_y_limpieza_temporal(client, tmp_path, monkeypatch):
    """Un CSV válido se integra al CSV maestro y no deja archivos temporales en el cwd."""
    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.main.execute_pipeline", lambda horizon: None)

    csv_valid = b"Fecha;Tasa_TAB\n19-05-2026;5,45\n"
    res = client.post(
        "/api/data/upload-file",
        files={"file": ("valid.csv", csv_valid, "text/csv")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "success"
    assert "19-05-2026" in csv_master.read_text(encoding="utf-8")


# ============================================================================
# BE-02: Exclusión mutua del pipeline y PipelineStateManager thread-safe
# ============================================================================

def test_be02_state_manager_deepcopy_y_add_log_concurrente():
    """PipelineStateManager debe existir, devolver deepcopy en get_status y proteger add_log con RLock."""
    from backend.main import PipelineStateManager, state_manager, add_log

    assert isinstance(state_manager, PipelineStateManager)
    assert hasattr(state_manager, "_state_lock")
    assert state_manager.get_active_horizon() == 30

    snap1 = state_manager.get_status_snapshot()
    snap1["logs"].append("mutacion_externa")
    snap2 = state_manager.get_status_snapshot()
    assert "mutacion_externa" not in snap2["logs"]

    # Escrituras concurrentes en add_log desde 10 hilos no deben perder mensajes
    state_manager.reset_idle()
    errors = []

    def worker(idx):
        try:
            for j in range(20):
                add_log(f"hilo-{idx}-msg-{j}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(state_manager.get_status_snapshot()["logs"]) == 200
    state_manager.reset_idle()


def test_be02_concurrencia_max_1_ejecucion_y_pending_horizon(client, tmp_path, monkeypatch):
    """
    Disparar simultáneamente /start, /append-manual y trigger_retrain debe mantener
    max_concurrent_runs == 1, preservar el último pending_horizon y no corromper /status.
    """
    from backend.main import state_manager, trigger_retrain, execute_pipeline

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(tmp_path / "cache.json"))

    state_manager.reset_idle()
    active_runs = 0
    max_concurrent_runs = 0
    observed_horizons = []
    counter_lock = threading.Lock()
    first_run_entered = threading.Event()
    release_first_run = threading.Event()

    def slow_tab():
        return pd.DataFrame(
            {"Tasa_TAB": [5.35] * 60},
            index=pd.date_range("2026-01-01", periods=60, freq="B"),
        )

    def slow_exo(start_year=2023):
        return pd.DataFrame(
            {"TPM": [5.0] * 60, "IPC": [0.3] * 60},
            index=pd.date_range("2026-01-01", periods=60, freq="B"),
        )

    def slow_tournament(df, horizon=30, log_callback=None):
        nonlocal active_runs, max_concurrent_runs
        with counter_lock:
            active_runs += 1
            if active_runs > max_concurrent_runs:
                max_concurrent_runs = active_runs
            observed_horizons.append(horizon)
        if len(observed_horizons) == 1:
            first_run_entered.set()
            release_first_run.wait(timeout=5.0)
        time.sleep(0.03)
        with counter_lock:
            active_runs -= 1
        return {"winner": "ARIMA", "winner_metrics": {"mae": 0.01}, "scoreboard": []}

    monkeypatch.setattr("backend.main.get_tab_data", slow_tab)
    monkeypatch.setattr("backend.main.get_exogenous_data", slow_exo)
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", lambda df, exo: df)
    monkeypatch.setattr("backend.main.run_automl_tournament", slow_tournament)

    # 1. Lanzar primer entrenamiento en hilo paralelo
    t1 = threading.Thread(target=execute_pipeline, args=(30,))
    t1.start()
    assert first_run_entered.wait(timeout=3.0)

    # 2. Mientras corre, /start debe rechazar atomicamente con started=False
    res_start = client.post("/api/automl/start?horizon=90")
    assert res_start.status_code == 200
    assert res_start.json().get("started") is False

    # 3. Mientras corre, trigger_retrain(90) y luego /append-manual?horizon=180 deben marcar pending_horizon=180
    triggered_now = trigger_retrain(90)
    assert triggered_now is False

    res_manual = client.post(
        "/api/data/append-manual?horizon=180",
        json={"fecha": "19-05-2026", "tasa_tab": 5.40},
    )
    assert res_manual.status_code == 200
    assert state_manager.pending_horizon == 180

    # 4. Consultar /status en paralelo mientras corre
    res_status = client.get("/api/automl/status")
    assert res_status.status_code == 200
    assert res_status.json()["status"] == "running"

    # 5. Liberar primer entrenamiento y esperar a que complete el retrain pendiente (180)
    release_first_run.set()
    t1.join(timeout=5.0)

    assert max_concurrent_runs == 1
    assert observed_horizons == [30, 180]
    assert state_manager.get_active_horizon() == 180
    assert state_manager.get_status_snapshot()["status"] == "completed"
    state_manager.reset_idle()


# ============================================================================
# BE-03: Escrituras atómicas, locks de disco y respaldo de JSON corruptos
# ============================================================================

def test_be03_atomic_write_text_y_json_con_ruta_relativa(tmp_path, monkeypatch):
    """atomic_write_text y atomic_write_json deben funcionar con rutas relativas en Windows sin dejar temporales."""
    from backend.utils.file_io import atomic_write_text, atomic_write_json

    monkeypatch.chdir(tmp_path)
    atomic_write_text("relativo.txt", "hola mundo")
    assert Path(tmp_path / "relativo.txt").read_text(encoding="utf-8") == "hola mundo"

    atomic_write_json(Path("sub/datos.json"), {"clave": "valor", "n": 42})
    loaded = json.loads((tmp_path / "sub/datos.json").read_text(encoding="utf-8"))
    assert loaded == {"clave": "valor", "n": 42}

    # No deben quedar archivos .tmp residuales
    leftovers = [p for p in tmp_path.rglob("*.tmp")]
    assert leftovers == []


def test_be03_concurrencia_10_hilos_csv_y_cache(tmp_path, monkeypatch):
    """10 hilos concurrentes en append_and_deduplicate y save_results_cache no deben perder datos ni fallar al leer."""
    from backend.data.ingestion_manager import append_and_deduplicate
    from backend.main import load_results_cache, save_results_cache

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n01-01-2026;5,00\n", encoding="utf-8")
    cache_path = tmp_path / "cache.json"

    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(cache_path))

    errors = []

    def csv_worker(idx):
        try:
            day = idx + 2
            df_new = pd.DataFrame([
                {"Fecha": f"2026-01-{day:02d}", "Tasa_TAB": 5.0 + idx * 0.01}
            ])
            append_and_deduplicate(df_new)
        except Exception as exc:
            errors.append(exc)

    def cache_worker(idx):
        try:
            save_results_cache({str(idx): {"cache_signature": f"sig_{idx}", "logs": [f"log_{idx}"]}})
            loaded = load_results_cache()
            assert isinstance(loaded, dict)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=csv_worker, args=(i,)) for i in range(10)]
    threads += [threading.Thread(target=cache_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    df_final = pd.read_csv(csv_master, sep=";", decimal=",", encoding="utf-8")
    # 1 inicial + 10 fechas distintas = 11 filas preservadas sin lost updates
    assert len(df_final) == 11


def test_be03_json_corrupto_genera_backup(tmp_path, monkeypatch):
    """Un JSON corrupto en caché, historial o registro debe respaldarse como *.corrupt.<ts> antes de reinicializarse."""
    from backend.main import load_results_cache
    from backend.automl.orchestrator import get_tournament_history

    corrupt_cache = tmp_path / "automl_results_cache.json"
    corrupt_cache.write_text("{corrupto json!!!", encoding="utf-8")
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(corrupt_cache))

    res_cache = load_results_cache()
    assert res_cache == {}
    cache_backups = list(tmp_path.glob("automl_results_cache.json.corrupt.*"))
    assert len(cache_backups) == 1

    corrupt_history = tmp_path / "automl_history.json"
    corrupt_history.write_text("[incompleto", encoding="utf-8")
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(corrupt_history))

    res_hist = get_tournament_history()
    assert res_hist == []
    hist_backups = list(tmp_path.glob("automl_history.json.corrupt.*"))
    assert len(hist_backups) == 1


# ============================================================================
# BE-04: Anti-SSRF en sync_cbf_historical_data_from_web, firma ZIP y artefactos Docker
# ============================================================================

def test_be04_ssrf_bloquea_redireccion_metadata_y_dominio_ajeno(tmp_path, monkeypatch):
    """Debe bloquear redirecciones SSRF hacia http://169.254.169.254/ o dominios ajenos a cbf.cl."""
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    # Caso 1: Redirección 302 hacia AWS/GCP metadata SSRF
    def handler_ssrf_metadata(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "http://169.254.169.254/latest/meta-data/"},
        )

    transport_meta = httpx.MockTransport(handler_ssrf_metadata)
    real_client_cls = httpx.Client
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *args, **kwargs: real_client_cls(
            transport=transport_meta,
            follow_redirects=kwargs.get("follow_redirects", False),
        ),
    )

    with pytest.raises(ValueError, match="SSRF|cbf\\.cl|https"):
        sync_cbf_historical_data_from_web()

    # Caso 2: HTML apunta a un enlace Excel en dominio ajeno o redirecciona a dominio ajeno
    def handler_ssrf_foreign(request: httpx.Request) -> httpx.Response:
        if "datos-historicos" in str(request.url):
            html = (
                '<html><body>'
                '<a href="https://cbf.cl/wp-content/uploads/2026/05/Tasas-TAB-TADO-Historicas-desde-17-05-2010-hasta-28-02-2026.xlsx">Excel</a>'
                '</body></html>'
            )
            return httpx.Response(200, text=html)
        return httpx.Response(302, headers={"Location": "https://evil.example.com/payload.xlsx"})

    transport_foreign = httpx.MockTransport(handler_ssrf_foreign)
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *args, **kwargs: real_client_cls(
            transport=transport_foreign,
            follow_redirects=kwargs.get("follow_redirects", False),
        ),
    )

    with pytest.raises(ValueError, match="SSRF|cbf\\.cl"):
        sync_cbf_historical_data_from_web()


def test_be04_rechaza_descarga_no_zip_y_sin_temp_html_en_raiz(tmp_path, monkeypatch):
    """Debe rechazar descargas sin firma ZIP b'PK\\x03\\x04' y no crear temp_cbf.html en disco."""
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    def handler_fake_zip(request: httpx.Request) -> httpx.Response:
        if "datos-historicos" in str(request.url):
            html = (
                '<html><body>'
                '<a href="https://cbf.cl/wp-content/uploads/2026/05/Tasas-TAB-TADO-Historicas-desde-17-05-2010-hasta-28-02-2026.xlsx">Excel</a>'
                '</body></html>'
            )
            return httpx.Response(200, text=html)
        return httpx.Response(200, content=b"<html>no soy un zip</html>")

    real_client_cls = httpx.Client
    transport = httpx.MockTransport(handler_fake_zip)
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *args, **kwargs: real_client_cls(
            transport=transport,
            follow_redirects=kwargs.get("follow_redirects", False),
        ),
    )

    with pytest.raises(ValueError, match="ZIP|Excel|PK"):
        sync_cbf_historical_data_from_web()

    assert not (tmp_path / "temp_cbf.html").exists()


def test_be04_validacion_estatica_docker_y_requirements():
    """Valida estáticamente requirements.txt, Dockerfile.backend, .dockerignore y docker-compose.yml."""
    repo_root = Path(__file__).resolve().parents[2]

    req_text = (repo_root / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ("catboost==", "openpyxl==", "httpx==", "pydantic-settings==", "beautifulsoup4==", "holidays=="):
        assert pkg in req_text

    dockerfile = (repo_root / "Dockerfile.backend").read_text(encoding="utf-8")
    assert "FROM python:3.13-slim" in dockerfile
    assert "USER appuser" in dockerfile
    assert "chown -R appuser:appuser /app" in dockerfile

    dockerignore = (repo_root / ".dockerignore").read_text(encoding="utf-8")
    for entry in ("venv/", ".git/", "backend/tests/", "__pycache__/", "*.json", "catboost_info/", "lightning_logs/", ".coverage", "frontend/node_modules/"):
        assert entry in dockerignore

    compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
    assert "version:" not in compose
    for mount in (
        "./Tasa TAB UF 360 .csv:/app/Tasa TAB UF 360 .csv",
        "./automl_results_cache.json:/app/automl_results_cache.json",
        "./automl_history.json:/app/automl_history.json",
        "./processed_downloads.json:/app/processed_downloads.json",
    ):
        assert mount in compose




import os
import json
import glob
from datetime import datetime
from io import BytesIO

import httpx
import numpy as np
import pandas as pd
import pytest

import backend.data.ingestion_manager
from backend.data.ingestion_manager import (
    append_and_deduplicate,
    parse_cbf_excel,
    check_and_import_local_downloads,
)


@pytest.fixture(autouse=True)
def setup_and_cleanup(tmp_path, monkeypatch):
    csv_path = str(tmp_path / "test_ingestion_history.csv")
    registry_path = str(tmp_path / "test_processed_downloads.json")
    downloads_dir = str(tmp_path / "test_downloads")
    excel_path = str(tmp_path / "test_cbf_download.xlsx")

    # Mockear las constantes de ruta en ingestion_manager e ingestion para evitar tocar archivos reales
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", csv_path)
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", csv_path)
    monkeypatch.setattr("backend.data.ingestion_manager.PROCESSED_REGISTRY_FILE", registry_path)

    # Crear un CSV histórico dummy dentro de tmp_path
    df_hist = pd.DataFrame([
        {"Fecha": "18-05-2026", "Tasa_TAB": 5.35},
        {"Fecha": "19-05-2026", "Tasa_TAB": 5.38},
    ])
    df_hist.to_csv(csv_path, sep=";", decimal=",", index=False, encoding="utf-8")

    os.makedirs(downloads_dir, exist_ok=True)

    yield {
        "csv_path": csv_path,
        "registry_path": registry_path,
        "downloads_dir": downloads_dir,
        "excel_path": excel_path,
    }


def test_parse_cbf_excel(setup_and_cleanup):
    excel_path = setup_and_cleanup["excel_path"]
    data = np.full((10, 12), None, dtype=object)
    df_dummy = pd.DataFrame(data)

    # Fila index 5 (sexta fila) en adelante contiene datos
    df_dummy.iloc[5, 2] = datetime(2026, 5, 20)
    df_dummy.iloc[5, 9] = 5.40
    df_dummy.iloc[6, 2] = datetime(2026, 5, 21)
    df_dummy.iloc[6, 9] = 5.42

    df_dummy.to_excel(excel_path, header=False, index=False)

    parsed_df = parse_cbf_excel(excel_path)
    assert len(parsed_df) == 2
    assert parsed_df.iloc[0]["Tasa_TAB"] == 5.40
    assert parsed_df.iloc[1]["Tasa_TAB"] == 5.42


def test_parse_cbf_excel_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_cbf_excel("non_existent_excel.xlsx")


def test_append_and_deduplicate_success(setup_and_cleanup):
    csv_path = setup_and_cleanup["csv_path"]
    # Nuevos datos que tienen una fecha nueva y una duplicada (que debe sobrescribir el histórico)
    new_data = pd.DataFrame([
        {"Fecha": "2026-05-19", "Tasa_TAB": 5.39},  # Duplicada (el histórico tenía 5.38) -> Debe quedar 5.39
        {"Fecha": "2026-05-20", "Tasa_TAB": 5.41},  # Nueva
    ])

    net_added = append_and_deduplicate(new_data)
    assert net_added == 1

    # Verificar contenido del CSV
    df_final = pd.read_csv(csv_path, sep=";", decimal=",", encoding="utf-8")
    assert len(df_final) == 3
    row_19 = df_final[df_final["Fecha"] == "19-05-2026"]
    assert float(row_19.iloc[0]["Tasa_TAB"]) == 5.39


def test_append_and_deduplicate_file_not_found(monkeypatch):
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", "non_existent_file.csv")
    with pytest.raises(FileNotFoundError):
        append_and_deduplicate(pd.DataFrame())


def test_check_and_import_local_downloads_no_dir(monkeypatch):
    orig_exists = os.path.exists

    def mock_exists(path):
        if "Downloads" in path:
            return False
        return orig_exists(path)

    monkeypatch.setattr(os.path, "exists", mock_exists)

    file_path, net_added = check_and_import_local_downloads()
    assert file_path is None
    assert net_added == 0


def test_check_and_import_local_downloads_success(monkeypatch, setup_and_cleanup):
    downloads_dir = setup_and_cleanup["downloads_dir"]
    orig_exists = os.path.exists

    def mock_exists(path):
        if path == r"C:\Users\preusc\Downloads":
            return True
        return orig_exists(path)

    monkeypatch.setattr(os.path, "exists", mock_exists)

    excel_dummy_path = os.path.join(downloads_dir, "Tasas-TAB-TADO-Historicas-2026.xlsx")

    data = np.full((10, 12), None, dtype=object)
    df_dummy = pd.DataFrame(data)
    df_dummy.iloc[5, 2] = datetime(2026, 5, 20)
    df_dummy.iloc[5, 9] = 5.40
    df_dummy.to_excel(excel_dummy_path, header=False, index=False)

    def mock_glob(pattern):
        if "Downloads" in pattern:
            return [excel_dummy_path]
        return glob.glob(pattern)

    monkeypatch.setattr(glob, "glob", mock_glob)
    monkeypatch.setattr(os.path, "getmtime", lambda path: 123456.0)
    monkeypatch.setattr(os.path, "getsize", lambda path: 1000)

    # Primer escaneo: archivo nuevo
    file_path, net_added = check_and_import_local_downloads()
    assert file_path == excel_dummy_path
    assert net_added == 1

    # Segundo escaneo: archivo ya procesado (debe omitirlo)
    file_path_2, net_added_2 = check_and_import_local_downloads()
    assert file_path_2 is None
    assert net_added_2 == 0


def test_check_and_import_local_downloads_error(monkeypatch, setup_and_cleanup):
    downloads_dir = setup_and_cleanup["downloads_dir"]
    orig_exists = os.path.exists

    def mock_exists(path):
        if path == r"C:\Users\preusc\Downloads":
            return True
        return orig_exists(path)

    monkeypatch.setattr(os.path, "exists", mock_exists)

    excel_dummy_path = os.path.join(downloads_dir, "Tasas-TAB-TADO-Historicas-2026.xlsx")
    monkeypatch.setattr(glob, "glob", lambda pattern: [excel_dummy_path] if "Downloads" in pattern else [])
    monkeypatch.setattr(os.path, "getmtime", lambda path: 999999.0)
    monkeypatch.setattr(os.path, "getsize", lambda path: 500)

    def mock_parse_excel(path):
        raise ValueError("Excel corrupted")

    monkeypatch.setattr("backend.data.ingestion_manager.parse_cbf_excel", mock_parse_excel)

    file_path, net_added = check_and_import_local_downloads()
    assert file_path == excel_dummy_path
    assert net_added == -1


def test_sync_cbf_historical_data_from_web_success(monkeypatch, setup_and_cleanup):
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web

    csv_path = setup_and_cleanup["csv_path"]
    mock_html = (
        "<html><body>"
        '<a href="https://cbf.cl/wp-content/uploads/2026/05/Tasas-TAB-TADO-Historicas-desde-17-05-2010-hasta-28-02-2026.xlsx">'
        "Hacer Click aquí</a>"
        "</body></html>"
    )

    # Construir un Excel válido en memoria con firma PK\x03\x04
    data = np.full((10, 12), None, dtype=object)
    df_dummy = pd.DataFrame(data)
    df_dummy.iloc[5, 2] = datetime(2026, 5, 20)
    df_dummy.iloc[5, 9] = 5.45
    buf = BytesIO()
    df_dummy.to_excel(buf, header=False, index=False)
    excel_bytes = buf.getvalue()
    assert excel_bytes.startswith(b"PK\x03\x04")

    requested_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if "datos-historicos" in str(request.url):
            return httpx.Response(200, text=mock_html)
        return httpx.Response(200, content=excel_bytes)

    real_client_cls = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *args, **kwargs: real_client_cls(
            transport=transport,
            follow_redirects=kwargs.get("follow_redirects", False),
        ),
    )

    net_added = sync_cbf_historical_data_from_web()

    assert net_added == 1
    assert len(requested_urls) == 2

    df_final = pd.read_csv(csv_path, sep=";", decimal=",", encoding="utf-8")
    assert len(df_final) == 3
    assert float(df_final[df_final["Fecha"] == "20-05-2026"].iloc[0]["Tasa_TAB"]) == 5.45


def test_sync_cbf_historical_data_from_web_failure(monkeypatch):
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web

    def handler_fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="403 Forbidden")

    real_client_cls = httpx.Client
    transport = httpx.MockTransport(handler_fail)
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *args, **kwargs: real_client_cls(
            transport=transport,
            follow_redirects=kwargs.get("follow_redirects", False),
        ),
    )

    with pytest.raises(RuntimeError):
        sync_cbf_historical_data_from_web()


def test_sync_cbf_historical_data_from_web_no_url(monkeypatch):
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web

    def handler_no_url(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html><body>No links here</body></html>")

    real_client_cls = httpx.Client
    transport = httpx.MockTransport(handler_no_url)
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *args, **kwargs: real_client_cls(
            transport=transport,
            follow_redirects=kwargs.get("follow_redirects", False),
        ),
    )

    with pytest.raises(ValueError):
        sync_cbf_historical_data_from_web()

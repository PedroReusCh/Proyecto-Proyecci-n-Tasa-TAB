import os
import json
import pytest
import glob
import pandas as pd
import numpy as np
from datetime import datetime
from backend.data.ingestion_manager import (
    append_and_deduplicate,
    parse_cbf_excel,
    check_and_import_local_downloads,
    PROCESSED_REGISTRY_FILE
)
import backend.data.ingestion_manager

TEST_CSV_PATH = "test_ingestion_history.csv"
TEST_EXCEL_PATH = "test_cbf_download.xlsx"
TEST_DOWNLOADS_DIR = "test_downloads"
TEST_REGISTRY_PATH = "test_processed_downloads.json"

@pytest.fixture(autouse=True)
def setup_and_cleanup(monkeypatch):
    # Mockear las constantes de ruta en ingestion_manager para evitar tocar archivos reales
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", TEST_CSV_PATH)
    monkeypatch.setattr("backend.data.ingestion_manager.PROCESSED_REGISTRY_FILE", TEST_REGISTRY_PATH)
    
    # Crear un CSV histórico dummy
    df_hist = pd.DataFrame([
        {"Fecha": "18-05-2026", "Tasa_TAB": 5.35},
        {"Fecha": "19-05-2026", "Tasa_TAB": 5.38}
    ])
    df_hist.to_csv(TEST_CSV_PATH, sep=';', decimal=',', index=False, encoding='utf-8')
    
    # Crear directorio dummy de descargas si es necesario
    if not os.path.exists(TEST_DOWNLOADS_DIR):
        os.makedirs(TEST_DOWNLOADS_DIR)
        
    yield
    
    # Cleanup de archivos creados
    for path in [TEST_CSV_PATH, TEST_EXCEL_PATH, TEST_REGISTRY_PATH]:
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass
                
    if os.path.exists(TEST_DOWNLOADS_DIR):
        import shutil
        shutil.rmtree(TEST_DOWNLOADS_DIR)

def test_parse_cbf_excel():
    # Crear archivo Excel dummy con estructura oficial de la CBF
    data = np.full((10, 12), None, dtype=object)
    df_dummy = pd.DataFrame(data)
    
    # Fila index 5 (sexta fila) en adelante contiene datos
    df_dummy.iloc[5, 2] = datetime(2026, 5, 20)
    df_dummy.iloc[5, 9] = 5.40
    df_dummy.iloc[6, 2] = datetime(2026, 5, 21)
    df_dummy.iloc[6, 9] = 5.42
    
    df_dummy.to_excel(TEST_EXCEL_PATH, header=False, index=False)
    
    parsed_df = parse_cbf_excel(TEST_EXCEL_PATH)
    assert len(parsed_df) == 2
    assert parsed_df.iloc[0]['Tasa_TAB'] == 5.40
    assert parsed_df.iloc[1]['Tasa_TAB'] == 5.42

def test_parse_cbf_excel_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_cbf_excel("non_existent_excel.xlsx")

def test_append_and_deduplicate_success():
    # Nuevos datos que tienen una fecha nueva y una duplicada (que debe sobrescribir el histórico)
    new_data = pd.DataFrame([
        {"Fecha": "2026-05-19", "Tasa_TAB": 5.39},  # Duplicada (el histórico tenía 5.38) -> Debe quedar 5.39
        {"Fecha": "2026-05-20", "Tasa_TAB": 5.41}   # Nueva
    ])
    
    net_added = append_and_deduplicate(new_data)
    # Total inicial era 2. Total final debe ser 3 (18-05 con 5.35, 19-05 con 5.39, 20-05 con 5.41).
    # El neto agregado es final (3) - inicial (2) = 1.
    assert net_added == 1
    
    # Verificar contenido del CSV
    df_final = pd.read_csv(TEST_CSV_PATH, sep=';', decimal=',', encoding='utf-8')
    assert len(df_final) == 3
    # Comprobar que el valor de 19-05 se actualizó de 5.38 a 5.39
    row_19 = df_final[df_final['Fecha'] == '19-05-2026']
    assert float(row_19.iloc[0]['Tasa_TAB']) == 5.39

def test_append_and_deduplicate_file_not_found(monkeypatch):
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", "non_existent_file.csv")
    with pytest.raises(FileNotFoundError):
        append_and_deduplicate(pd.DataFrame())

def test_check_and_import_local_downloads_no_dir(monkeypatch):
    # Mockear carpeta de descargas a una inexistente
    monkeypatch.setattr(backend.data.ingestion_manager, "check_and_import_local_downloads", 
                        lambda: check_and_import_local_downloads())
    
    orig_exists = os.path.exists
    def mock_exists(path):
        if "Downloads" in path:
            return False
        return orig_exists(path)
    monkeypatch.setattr(os.path, "exists", mock_exists)
    
    file_path, net_added = check_and_import_local_downloads()
    assert file_path is None
    assert net_added == 0

def test_check_and_import_local_downloads_success(monkeypatch):
    # Mockear os.path.exists para simular que existe el directorio dummy de descargas
    orig_exists = os.path.exists
    def mock_exists(path):
        if path == r"C:\Users\preusc\Downloads":
            return True
        return orig_exists(path)
    monkeypatch.setattr(os.path, "exists", mock_exists)
    
    # Crear un excel dummy oficial en el directorio dummy y mockear glob.glob para retornar este archivo
    excel_dummy_path = os.path.join(TEST_DOWNLOADS_DIR, "Tasas-TAB-TADO-Historicas-2026.xlsx")
    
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
    
    # Mockear os.path.getmtime y getsize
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

def test_check_and_import_local_downloads_error(monkeypatch):
    orig_exists = os.path.exists
    def mock_exists(path):
        if path == r"C:\Users\preusc\Downloads":
            return True
        return orig_exists(path)
    monkeypatch.setattr(os.path, "exists", mock_exists)
    
    excel_dummy_path = os.path.join(TEST_DOWNLOADS_DIR, "Tasas-TAB-TADO-Historicas-2026.xlsx")
    
    # Mockear glob
    monkeypatch.setattr(glob, "glob", lambda pattern: [excel_dummy_path] if "Downloads" in pattern else [])
    # Mockear getmtime y getsize para forzar un archivo nuevo
    monkeypatch.setattr(os.path, "getmtime", lambda path: 999999.0)
    monkeypatch.setattr(os.path, "getsize", lambda path: 500)
    
    # Forzar error de parseo en excel
    def mock_parse_excel(path):
        raise ValueError("Excel corrupted")
    monkeypatch.setattr("backend.data.ingestion_manager.parse_cbf_excel", mock_parse_excel)
    
    file_path, net_added = check_and_import_local_downloads()
    assert file_path == excel_dummy_path
    assert net_added == -1


def test_sync_cbf_historical_data_from_web_success(monkeypatch):
    import subprocess
    from unittest.mock import MagicMock
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web
    
    # 1. Preparar HTML simulado con el enlace del Excel
    mock_html = (
        '<html><body>'
        '<a href="https://cbf.cl/wp-content/uploads/2026/05/Tasas-TAB-TADO-Historicas-desde-17-05-2010-hasta-28-02-2026.xlsx">'
        'Hacer Click aquí</a>'
        '</body></html>'
    )
    
    # Ruta donde la función intentará descargar el archivo temporal
    temp_excel_path = "cbf_historical_temp.xlsx"
    
    # Eliminar si existe por alguna razón
    if os.path.exists(temp_excel_path):
        os.remove(temp_excel_path)
        
    call_count = 0
    
    def mock_run(args, **kwargs):
        nonlocal call_count
        call_count += 1
        
        mock_result = MagicMock()
        mock_result.returncode = 0
        
        if call_count == 1:
            # Primera llamada: obtener el HTML
            mock_result.stdout = mock_html
            mock_result.stderr = ""
        elif call_count == 2:
            # Segunda llamada: descargar el archivo Excel
            # Creamos físicamente un excel dummy en la ruta esperada
            data = np.full((10, 12), None, dtype=object)
            df_dummy = pd.DataFrame(data)
            df_dummy.iloc[5, 2] = datetime(2026, 5, 20)
            df_dummy.iloc[5, 9] = 5.45
            df_dummy.to_excel(temp_excel_path, header=False, index=False)
            
            mock_result.stdout = ""
            mock_result.stderr = ""
            
        return mock_result

    monkeypatch.setattr(subprocess, "run", mock_run)
    
    # Llamar a la función
    net_added = sync_cbf_historical_data_from_web()
    
    # El CSV inicial tenía 2 registros (18-05 y 19-05). El Excel inyecta 20-05.
    # El neto agregado debe ser 1.
    assert net_added == 1
    assert call_count == 2
    
    # El archivo temporal debe haberse limpiado
    assert not os.path.exists(temp_excel_path)
    
    # Verificar que el CSV contiene el registro nuevo
    df_final = pd.read_csv(TEST_CSV_PATH, sep=';', decimal=',', encoding='utf-8')
    assert len(df_final) == 3
    assert float(df_final[df_final['Fecha'] == '20-05-2026'].iloc[0]['Tasa_TAB']) == 5.45


def test_sync_cbf_historical_data_from_web_failure(monkeypatch):
    import subprocess
    from unittest.mock import MagicMock
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web
    
    def mock_run_fail(args, **kwargs):
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "Connection refused"
        mock_result.stdout = ""
        return mock_result
        
    monkeypatch.setattr(subprocess, "run", mock_run_fail)
    
    # La función debe propagar el error si curl falla
    with pytest.raises(RuntimeError):
        sync_cbf_historical_data_from_web()


def test_sync_cbf_historical_data_from_web_no_url(monkeypatch):
    import subprocess
    from unittest.mock import MagicMock
    from backend.data.ingestion_manager import sync_cbf_historical_data_from_web
    
    def mock_run_no_url(args, **kwargs):
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "<html><body>No links here</body></html>"
        mock_result.stderr = ""
        return mock_result
        
    monkeypatch.setattr(subprocess, "run", mock_run_no_url)
    
    with pytest.raises(ValueError):
        sync_cbf_historical_data_from_web()


from fastapi import FastAPI, BackgroundTasks, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import shutil
import pandas as pd
import threading
import time

import sys
import os

# Asegurar que tanto 'backend' como el directorio raíz del proyecto estén en sys.path
backend_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(backend_dir)

if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data.ingestion import get_tab_data
from data.external_api import get_exogenous_data
from eda.exploratory import run_eda
from features.engineering import build_features
from automl.orchestrator import run_automl_tournament, get_tournament_history
from utils.reproducibility import set_global_seed
from data.ingestion_manager import (
    append_and_deduplicate, 
    parse_cbf_excel, 
    check_and_import_local_downloads,
    sync_cbf_historical_data_from_web
)

app = FastAPI(
    title="Tasa TAB AutoML Engine",
    description="Motor de Machine Learning para estimación temporal de Tasa Activa Bancaria.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import json

# Ruta del archivo de caché persistente en disco
CACHE_FILE_PATH = os.path.join(project_root, "automl_results_cache.json")

# Variable global en memoria para guardar el último resultado y logs dinámicos
LATEST_RESULTS = {
    "status": "idle",
    "eda": None,
    "automl": None,
    "logs": [],
    "cache_signature": None
}

# Variable en memoria para evitar llamadas de red a mindicador.cl excesivas en el polling
_DATA_SIGNATURE_BASE = None

def load_results_cache() -> dict:
    """Carga el caché persistente de torneos desde disco."""
    if os.path.exists(CACHE_FILE_PATH):
        try:
            with open(CACHE_FILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error cargando caché de AutoML en disco: {e}")
    return {}

def save_results_cache(cache: dict):
    """Guarda el caché persistente de torneos en disco."""
    try:
        with open(CACHE_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error guardando caché de AutoML en disco: {e}")

def get_data_signature_base() -> str:
    """Obtiene o calcula la firma base de los datos (TAB + exógenas) sin repetir llamadas a red innecesarias."""
    global _DATA_SIGNATURE_BASE
    if _DATA_SIGNATURE_BASE is None:
        try:
            df_tab = get_tab_data()
            df_exo = get_exogenous_data(start_year=2023)
            _DATA_SIGNATURE_BASE = f"{df_tab.index.max()}_{len(df_tab)}_{df_exo.index.max()}_{len(df_exo)}"
        except Exception as e:
            print(f"Error al calcular firma base de datos (usando firma temporal): {e}")
            _DATA_SIGNATURE_BASE = "error_fallback_sig"
    return _DATA_SIGNATURE_BASE

def add_log(message: str):
    """Registra un mensaje de log con timestamp y lo anexa a la lista para el frontend."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    formatted_msg = f"[{timestamp}] {message}"
    print(formatted_msg)
    LATEST_RESULTS["logs"].append(formatted_msg)

def execute_pipeline(horizon: int):
    """Ejecuta todo el flujo asincrono en background con soporte para logs progresivos y caché inteligente."""
    global LATEST_RESULTS, _DATA_SIGNATURE_BASE
    try:
        set_global_seed(42)
        LATEST_RESULTS["status"] = "running"
        LATEST_RESULTS["logs"] = []
        
        add_log("Iniciando Pipeline de Ingesta y Procesamiento de Datos...")
        
        # 1. Ingesta
        add_log("Cargando serie histórica de Tasa TAB desde CSV...")
        df_tab = get_tab_data()
        
        add_log("Consultando variables exógenas (TPM e IPC) a través de micro-scrapers...")
        df_exo = get_exogenous_data(start_year=2023)
        
        # Actualizar firma base e individual
        sig_base = f"{df_tab.index.max()}_{len(df_tab)}_{df_exo.index.max()}_{len(df_exo)}"
        _DATA_SIGNATURE_BASE = sig_base
        sig = f"{sig_base}_{horizon}"
        
        # Comprobar si ya existe en el caché persistente en disco para este horizonte
        cache = load_results_cache()
        horizon_str = str(horizon)
        if horizon_str in cache and cache[horizon_str].get("cache_signature") == sig:
            add_log(" [Caché] Datos históricos y horizonte sin variaciones detectadas en disco.")
            add_log(" [Caché] Cargando de forma instantánea resultados optimizados de AutoML y EDA...")
            cached_entry = cache[horizon_str]
            LATEST_RESULTS["eda"] = cached_entry.get("eda")
            LATEST_RESULTS["automl"] = cached_entry.get("automl")
            LATEST_RESULTS["logs"].extend(cached_entry.get("logs", []))
            LATEST_RESULTS["cache_signature"] = sig
            LATEST_RESULTS["status"] = "completed"
            return
            
        # 2. EDA
        add_log("Ejecutando Análisis Exploratorio de Datos (EDA) y pruebas de estacionariedad...")
        eda_report = run_eda(df_tab.tail(1000), df_exo)
        LATEST_RESULTS["eda"] = eda_report
        
        # 3. Features
        add_log("Aplicando Ingeniería de Características (rezagos de 1, 7 y 30 días, medias móviles)...")
        df_feats = build_features(df_tab.tail(1000), df_exo)
        
        # 4. Torneo AutoML
        add_log(f"Lanzando torneo de competencia AutoML concurrente (Horizonte de proyección: {horizon} días)...")
        torneo = run_automl_tournament(df_feats, horizon=horizon, log_callback=add_log)
        LATEST_RESULTS["automl"] = torneo
        
        # Guardar firma para próximas consultas
        LATEST_RESULTS["cache_signature"] = sig
        LATEST_RESULTS["status"] = "completed"
        add_log("Pipeline AutoML v3.0 finalizado con éxito absoluto. Resultados listos.")
        
        # Guardar en el caché persistente en disco
        cache[horizon_str] = {
            "cache_signature": sig,
            "eda": LATEST_RESULTS["eda"],
            "automl": LATEST_RESULTS["automl"],
            "logs": LATEST_RESULTS["logs"]
        }
        save_results_cache(cache)
        
    except Exception as e:
        LATEST_RESULTS["status"] = "error"
        add_log(f"🚨 ERROR CRÍTICO en el pipeline: {str(e)}")

def start_background_watcher():
    """Lanza un hilo demonio que monitorea periódicamente la carpeta de Descargas e ingesta web de la CBF."""
    def watcher_thread():
        global _DATA_SIGNATURE_BASE
        # Esperar 5 segundos a que la API levante por completo
        time.sleep(5)
        print(" [Auto-Detector] Hilo de monitoreo de Descargas e Ingesta Web iniciado.")
        
        last_web_sync_time = 0  # 0 para forzar la primera sincronización al inicio
        
        while True:
            # 1. Monitoreo Local de Descargas (cada 10 segundos)
            try:
                file_path, net_added = check_and_import_local_downloads()
                if file_path:
                    if net_added > 0:
                        add_log(f"🔔 [Auto-Detector] Excel oficial de la CBF detectado en Descargas: '{os.path.basename(file_path)}'")
                        add_log(f"✅ [Auto-Detector] Se acoplaron e integraron con éxito {net_added} registros nuevos/actualizados.")
                        LATEST_RESULTS["cache_signature"] = None
                        _DATA_SIGNATURE_BASE = None
                        execute_pipeline(30)
                    elif net_added == -1:
                        add_log(f"⚠️ [Auto-Detector] Archivo de la CBF '{os.path.basename(file_path)}' detectado en Descargas pero falló la importación.")
            except Exception as e:
                print(f"Error en hilo de Auto-Detector Local: {e}")
                
            # 2. Monitoreo Web de la CBF (cada 1 hora = 3600 segundos)
            current_time = time.time()
            if current_time - last_web_sync_time >= 3600:
                print(" [Auto-Detector Web] Iniciando sincronización web automática de la CBF...")
                try:
                    web_added = sync_cbf_historical_data_from_web()
                    last_web_sync_time = current_time
                    if web_added > 0:
                        add_log(f"🔔 [Auto-Detector Web] Nueva data detectada y sincronizada directamente desde la CBF!")
                        add_log(f"✅ [Auto-Detector Web] Se acoplaron {web_added} registros nuevos directamente desde la web.")
                        LATEST_RESULTS["cache_signature"] = None
                        _DATA_SIGNATURE_BASE = None
                        execute_pipeline(30)
                    else:
                        print(" [Auto-Detector Web] Sincronización automática finalizada sin cambios detectados.")
                except Exception as e:
                    print(f"Error en sincronización web automática en segundo plano: {e}")
                    # Reintentar un poco antes si falla (ej. en 5 minutos en vez de 1 hora)
                    last_web_sync_time = current_time - 3300  # Vuelve a intentar en 300s (5m)
            
            time.sleep(10)


    t = threading.Thread(target=watcher_thread, daemon=True)
    t.start()

@app.on_event("startup")
def startup_event():
    start_background_watcher()

class ManualRecord(BaseModel):
    fecha: str # Formato "DD-MM-YYYY"
    tasa_tab: float

@app.get("/")
def read_root():
    return {"message": "AutoML Engine is running"}

@app.post("/api/data/append-manual")
def append_manual(record: ManualRecord, background_tasks: BackgroundTasks):
    """
    Ingresa una fila manual (Fecha y Tasa_TAB) directamente desde el Frontend,
    deduplica y ejecuta asincronamente el reentrenamiento de la suite de AutoML.
    """
    try:
        fecha_parsed = datetime.strptime(record.fecha, "%d-%m-%Y")
        df = pd.DataFrame([{
            'Fecha': fecha_parsed,
            'Tasa_TAB': record.tasa_tab
        }])
        
        net_added = append_and_deduplicate(df)
        
        # Invalidar la firma del caché para asegurar que no se salte el entrenamiento
        global _DATA_SIGNATURE_BASE
        LATEST_RESULTS["cache_signature"] = None
        _DATA_SIGNATURE_BASE = None
        
        # Disparar pipeline en segundo plano (Horizonte de 30 días por defecto)
        background_tasks.add_task(execute_pipeline, 30)
        
        return {
            "status": "success",
            "message": f"Registro ingresado con exito. Neto agregado/actualizado: {net_added} fila.",
            "auto_train_triggered": True
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/data/upload-file")
def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Permite cargar un archivo de actualizacion (CSV o Excel) mediante arrastrar y soltar
    o seleccion en la interfaz, deduplica contra el historico y reentrena.
    """
    temp_path = f"temp_{file.filename}"
    try:
        # Guardar archivo en disco temporalmente
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Determinar extension y parsear
        if file.filename.endswith('.xlsx') or file.filename.endswith('.xls'):
            df = parse_cbf_excel(temp_path)
        else:
            # Asumir CSV
            df = pd.read_csv(temp_path, sep=';', decimal=',', encoding='utf-8')
            df.columns = ['Fecha', 'Tasa_TAB']
            
        net_added = append_and_deduplicate(df)
        
        # Eliminar archivo temporal
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        # Invalida firma del cache
        global _DATA_SIGNATURE_BASE
        LATEST_RESULTS["cache_signature"] = None
        _DATA_SIGNATURE_BASE = None
        
        # Reentrenamiento
        background_tasks.add_task(execute_pipeline, 30)
        
        return {
            "status": "success",
            "message": f"Archivo '{file.filename}' acoplado con exito. Neto agregado/actualizado: {net_added} filas.",
            "auto_train_triggered": True
        }
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/data/import-cbf-excel")
def import_cbf_excel_local(background_tasks: BackgroundTasks):
    """
    Fuerza el escaneo instantáneo de la carpeta de Descargas del usuario y
    acopla cualquier archivo nuevo encontrado.
    """
    try:
        file_path, net_added = check_and_import_local_downloads()
        if file_path:
            if net_added > 0:
                global _DATA_SIGNATURE_BASE
                LATEST_RESULTS["cache_signature"] = None
                _DATA_SIGNATURE_BASE = None
                background_tasks.add_task(execute_pipeline, 30)
                return {
                    "status": "success",
                    "message": f"Excel de la CBF '{os.path.basename(file_path)}' importado con éxito. Neto agregado/actualizado: {net_added} filas.",
                    "auto_train_triggered": True
                }
            elif net_added == 0:
                return {
                    "status": "success",
                    "message": f"El archivo '{os.path.basename(file_path)}' ya había sido procesado previamente. No se requieren cambios.",
                    "auto_train_triggered": False
                }
            else:
                raise HTTPException(status_code=400, detail="Ocurrió un error al procesar el archivo Excel detectado.")
        else:
            raise HTTPException(
                status_code=404, 
                detail="No se encontraron archivos Excel oficiales de la CBF ('Tasas-TAB-TADO-Historicas-*.xlsx') en tu carpeta de Descargas (C:\\Users\\preusc\\Downloads)"
            )
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/data/sync-cbf-web")
def sync_cbf_web(background_tasks: BackgroundTasks):
    """
    Se conecta directamente al portal de la CBF, descarga de forma automática
    e invisible el Excel histórico, acopla los datos y dispara el reentrenamiento
    si se detectan nuevos registros en el portal.
    """
    try:
        add_log("Iniciando sincronización web interactiva con el portal oficial de la CBF...")
        net_added = sync_cbf_historical_data_from_web()
        
        if net_added > 0:
            add_log(f"✅ Sincronización web exitosa. Se incorporaron {net_added} registros nuevos.")
            global _DATA_SIGNATURE_BASE
            LATEST_RESULTS["cache_signature"] = None
            _DATA_SIGNATURE_BASE = None
            # Disparar reentrenamiento en segundo plano
            background_tasks.add_task(execute_pipeline, 30)
            return {
                "status": "success",
                "message": f"Sincronización directa exitosa. Se acoplaron {net_added} registros nuevos del portal CBF. Reentrenamiento iniciado.",
                "net_added": net_added,
                "auto_train_triggered": True
            }
        else:
            add_log("Sincronización web completada. La serie histórica ya está al día con el portal de la CBF.")
            return {
                "status": "success",
                "message": "La base de datos de tasas históricas ya se encuentra 100% al día con el portal oficial de la CBF.",
                "net_added": 0,
                "auto_train_triggered": False
            }
    except Exception as e:
        add_log(f"❌ Falló la sincronización directa: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Ocurrió un error al conectarse o descargar del portal de la CBF: {str(e)}"
        )

@app.post("/api/automl/start")

def start_automl(background_tasks: BackgroundTasks, horizon: int = 30):
    """Inicia el proceso de reentrenamiento autonomo en background con el horizonte dinamico solicitado."""
    if LATEST_RESULTS["status"] == "running":
        return {"message": "El entrenamiento ya esta en curso."}
        
    background_tasks.add_task(execute_pipeline, horizon)
    return {"message": f"Competencia AutoML (horizonte: {horizon} dias) iniciada en segundo plano."}

@app.get("/api/automl/status")
def get_status(horizon: int = None):
    """Consulta el estado, logs e historial para un horizonte específico usando el caché inteligente."""
    global LATEST_RESULTS, _DATA_SIGNATURE_BASE
    
    if LATEST_RESULTS["status"] == "running":
        return LATEST_RESULTS
        
    if horizon is not None:
        sig_base = get_data_signature_base()
        sig = f"{sig_base}_{horizon}"
        
        # Primero ver si el LATEST_RESULTS en memoria ya tiene el horizonte y firma correctos
        if LATEST_RESULTS["cache_signature"] == sig and LATEST_RESULTS["automl"] is not None:
            return LATEST_RESULTS
            
        # Si no, ver en el caché persistente en disco
        cache = load_results_cache()
        horizon_str = str(horizon)
        if horizon_str in cache:
            cached_entry = cache[horizon_str]
            if cached_entry.get("cache_signature") == sig:
                # Restaurar a LATEST_RESULTS en memoria
                LATEST_RESULTS["status"] = "completed"
                LATEST_RESULTS["eda"] = cached_entry.get("eda")
                LATEST_RESULTS["automl"] = cached_entry.get("automl")
                LATEST_RESULTS["logs"] = cached_entry.get("logs", [])
                LATEST_RESULTS["cache_signature"] = sig
                return LATEST_RESULTS
        
        # Si no coincide o no hay caché, resetear a idle para este horizonte
        LATEST_RESULTS["status"] = "idle"
        LATEST_RESULTS["eda"] = None
        LATEST_RESULTS["automl"] = None
        LATEST_RESULTS["logs"] = [f"Sin proyección entrenada en caché para {horizon} días con los datos actuales."]
        LATEST_RESULTS["cache_signature"] = None
        
    return LATEST_RESULTS

@app.get("/api/automl/history")
def get_history():
    """Consulta el historial de torneos pasados."""
    return get_tournament_history()

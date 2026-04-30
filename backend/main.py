from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.ingestion import get_tab_data
from data.external_api import get_exogenous_data
from eda.exploratory import run_eda
from features.engineering import build_features
from automl.orchestrator import run_automl_tournament, get_tournament_history
from utils.reproducibility import set_global_seed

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

# Variable global en memoria para guardar el último resultado (en pro de simplificar la base de datos local)
LATEST_RESULTS = {
    "status": "idle",
    "eda": None,
    "automl": None
}

def execute_pipeline():
    """Ejecuta todo el flujo asincrono en background para liberar requests del frontend"""
    global LATEST_RESULTS
    try:
        # Garantizar reproducibilidad en cada ejecución del pipeline
        set_global_seed(42)
        
        LATEST_RESULTS["status"] = "running"
        
        # 1. Ingesta
        df_tab = get_tab_data()
        df_exo = get_exogenous_data(start_year=2023) # Para no tardar extraemos des de 2023
        
        # 2. EDA
        eda_report = run_eda(df_tab.tail(1000), df_exo)
        LATEST_RESULTS["eda"] = eda_report
        
        # 3. Features
        df_feats = build_features(df_tab.tail(1000), df_exo)
        
        # 4. Torneo AutoML
        torneo = run_automl_tournament(df_feats)
        LATEST_RESULTS["automl"] = torneo
        
        LATEST_RESULTS["status"] = "completed"
        
    except Exception as e:
        LATEST_RESULTS["status"] = f"error: {str(e)}"

@app.get("/")
def read_root():
    return {"message": "AutoML Engine is running"}

@app.post("/api/automl/start")
def start_automl(background_tasks: BackgroundTasks):
    """Inicia el proceso de reentrenamiento autónomo en background."""
    if LATEST_RESULTS["status"] == "running":
        return {"message": "El entrenamiento ya está en curso."}
        
    background_tasks.add_task(execute_pipeline)
    return {"message": "Competencia AutoML iniciada en segundo plano."}

@app.get("/api/automl/status")
def get_status():
    """Consulta el estado y los resultados actuales."""
    return LATEST_RESULTS

@app.get("/api/automl/history")
def get_history():
    """Consulta el historial de torneos pasados."""
    return get_tournament_history()

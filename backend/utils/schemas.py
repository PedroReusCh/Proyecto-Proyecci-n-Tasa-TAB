import math
from datetime import date, datetime
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TabRowSchema(BaseModel):
    """Esquema de validación estricto para una fila de la Tasa TAB."""

    Fecha: date
    Tasa_TAB: Annotated[float, Field(allow_inf_nan=False, le=100.0)]

    @field_validator("Tasa_TAB")
    @classmethod
    def tasa_positiva(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("La tasa TAB debe ser un número finito")
        if v < 0:
            raise ValueError("La tasa TAB no puede ser negativa")
        return v


class ExogenousRowSchema(BaseModel):
    """Esquema de validación estricto para variables macroeconómicas exógenas."""

    Fecha: date
    TPM: Annotated[Optional[float], Field(default=None, allow_inf_nan=False)]
    IPC: Annotated[Optional[float], Field(default=None, allow_inf_nan=False)]

    @field_validator("TPM", "IPC")
    @classmethod
    def valores_validos(cls, v: Optional[float]) -> Optional[float]:
        if v is not None:
            if not math.isfinite(v) or v < -100:  # IPC podría ser negativo, pero no extremo
                raise ValueError("Valor macroeconómico fuera de rango realista")
        return v


class ManualRecord(BaseModel):
    """Esquema de entrada para el ingreso manual de tasa TAB en formato DD-MM-YYYY."""

    fecha: str
    tasa_tab: Annotated[float, Field(allow_inf_nan=False, le=100.0)]

    @field_validator("fecha")
    @classmethod
    def validar_formato_fecha(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("La fecha debe ser una cadena en formato DD-MM-YYYY")
        v_clean = v.strip()
        if len(v_clean) != 10:
            raise ValueError("La fecha debe tener formato exacto DD-MM-YYYY")
        try:
            datetime.strptime(v_clean, "%d-%m-%Y")
        except ValueError as exc:
            raise ValueError("La fecha debe ser válida y tener formato DD-MM-YYYY") from exc
        return v_clean

    @field_validator("tasa_tab")
    @classmethod
    def validar_tasa_tab(cls, v: float) -> float:
        return TabRowSchema.tasa_positiva(v)


class RootResponse(BaseModel):
    """Esquema de respuesta del endpoint raíz."""

    message: str


class IngestResponse(BaseModel):
    """Esquema de respuesta estándar para endpoints de ingesta de datos."""

    status: str
    message: str
    auto_train_triggered: bool
    net_added: Optional[int] = None
    discarded_rows: Optional[int] = 0
    horizon: int = 30


class SyncWebResponse(IngestResponse):
    """Esquema de respuesta para sincronización web con el portal CBF."""

    net_added: int


class StartResponse(BaseModel):
    """Esquema de respuesta para inicio de entrenamiento AutoML."""

    message: str
    started: bool = True
    horizon: int = 30


class StatusResponse(BaseModel):
    """Esquema de respuesta para el estado global del pipeline AutoML."""

    status: Literal["idle", "running", "completed", "error"]
    eda: Optional[dict[str, Any]] = None
    automl: Optional[dict[str, Any]] = None
    logs: list[str] = Field(default_factory=list)
    cache_signature: Optional[str] = None
    exogenous_degraded: bool = False
    active_horizon: Optional[int] = None


class HistoryEntry(BaseModel):
    """Esquema de una entrada del historial de torneos AutoML."""

    timestamp: str = ""
    model_name: str
    metrics: dict[str, Any]
    params: dict[str, Any] = Field(default_factory=dict)
    feature_importances: dict[str, float] = Field(default_factory=dict)
    scoreboard: list[dict[str, Any]] = Field(default_factory=list)

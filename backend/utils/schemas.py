from pydantic import BaseModel, field_validator
from datetime import date
from typing import Optional

class TabRowSchema(BaseModel):
    """Esquema de validación para una fila de la Tasa TAB."""
    Fecha: date
    Tasa_TAB: float

    @field_validator('Tasa_TAB')
    @classmethod
    def tasa_positiva(cls, v: float) -> float:
        if v < 0:
            raise ValueError('La tasa TAB no puede ser negativa')
        return v

class ExogenousRowSchema(BaseModel):
    """Esquema de validación para variables macroeconómicas exógenas."""
    Fecha: date
    TPM: Optional[float] = None
    IPC: Optional[float] = None

    @field_validator('TPM', 'IPC')
    @classmethod
    def valores_validos(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v < -100: # IPC podría ser negativo, pero no extremo
            raise ValueError('Valor macroeconómico fuera de rango realista')
        return v

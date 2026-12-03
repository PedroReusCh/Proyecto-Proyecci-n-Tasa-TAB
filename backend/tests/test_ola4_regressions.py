import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_detener_bat_findstr_regex_captures_real_windows_netstat_listening_pids():
    """
    Regresión BE-14: Detener_TAB_AutoML.bat debe usar un patrón findstr capaz de
    coincidir con la salida real de `netstat -aon` en Windows, donde la columna
    Foreign Address (ej. `0.0.0.0:0` o `[::]:0`) separa `:<PORT>` de `LISTENING`.
    Con `:%PORT% *LISTENING` (sin `.*`), findstr no encuentra ningún PID y el script no detiene nada.
    """
    stop_bat = (REPO_ROOT / "Detener_TAB_AutoML.bat").read_text(encoding="utf-8")
    match = re.search(r'findstr\s+/r\s+/c:"([^"]+)"', stop_bat, flags=re.IGNORECASE)
    assert match is not None, "No se encontró el comando findstr /r /c:\"...\" en Detener_TAB_AutoML.bat"

    raw_pattern = match.group(1)
    pattern_8000 = raw_pattern.replace("%PORT%", "8000")
    pattern_5173 = raw_pattern.replace("%PORT%", "5173")

    sample_netstat = (
        "  TCP    127.0.0.1:8000         0.0.0.0:0              LISTENING       12345\r\n"
        "  TCP    [::1]:8000             [::]:0                 LISTENING       23456\r\n"
        "  TCP    127.0.0.1:80001        0.0.0.0:0              LISTENING       99999\r\n"
        "  TCP    127.0.0.1:5173         0.0.0.0:0              LISTENING       54321\r\n"
        "  TCP    127.0.0.1:54321        127.0.0.1:8000         ESTABLISHED     77777\r\n"
    )

    if not sys.platform.startswith("win"):
        pytest.skip("Prueba específica de comportamiento de findstr.exe en Windows")

    proc_8000 = subprocess.run(
        ["findstr", "/r", f"/c:{pattern_8000}"],
        input=sample_netstat,
        text=True,
        capture_output=True,
        timeout=10,
    )
    out_8000 = proc_8000.stdout
    assert "12345" in out_8000, (
        f"El patrón '{pattern_8000}' de Detener_TAB_AutoML.bat no capturó el PID 12345 en netstat IPv4 real."
    )
    assert "23456" in out_8000, (
        f"El patrón '{pattern_8000}' de Detener_TAB_AutoML.bat no capturó el PID 23456 en netstat IPv6 real."
    )
    assert "99999" not in out_8000, (
        f"El patrón '{pattern_8000}' capturó erróneamente el puerto 80001 (PID 99999)."
    )
    assert "77777" not in out_8000, (
        f"El patrón '{pattern_8000}' capturó erróneamente conexión ESTABLISHED (PID 77777)."
    )

    proc_5173 = subprocess.run(
        ["findstr", "/r", f"/c:{pattern_5173}"],
        input=sample_netstat,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert "54321" in proc_5173.stdout, (
        f"El patrón '{pattern_5173}' de Detener_TAB_AutoML.bat no capturó el PID 54321 en puerto 5173."
    )

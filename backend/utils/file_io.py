import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Union


def atomic_write_text(
    target_path: Union[str, Path],
    content: str,
    encoding: str = "utf-8",
) -> None:
    """
    Escribe texto de forma atómica en el mismo directorio que target_path
    usando NamedTemporaryFile + flush + os.fsync + os.replace.
    Compatible con rutas relativas en Windows y POSIX.
    """
    target = Path(target_path).resolve()
    parent_dir = target.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            newline="",
            dir=str(parent_dir),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, str(target))
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def atomic_write_json(
    target_path: Union[str, Path],
    data: Any,
    indent: int = 2,
    ensure_ascii: bool = False,
) -> None:
    """Serializa datos a JSON y los persiste atómicamente en disco."""
    payload = json.dumps(data, ensure_ascii=ensure_ascii, indent=indent)
    atomic_write_text(target_path, payload, encoding="utf-8")


def backup_corrupt_file(target_path: Union[str, Path]) -> Optional[Path]:
    """
    Respalda un archivo JSON corrupto renombrándolo/copiándolo como
    '<nombre>.corrupt.<timestamp_ms>' antes de reinicializarlo.
    """
    target = Path(target_path).resolve()
    if not target.exists():
        return None

    timestamp = int(time.time() * 1000)
    backup_path = target.with_name(f"{target.name}.corrupt.{timestamp}")
    counter = 0
    while backup_path.exists():
        counter += 1
        backup_path = target.with_name(f"{target.name}.corrupt.{timestamp}_{counter}")

    try:
        os.replace(str(target), str(backup_path))
    except OSError:
        shutil.copy2(str(target), str(backup_path))
    return backup_path

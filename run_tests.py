import subprocess
import sys

# Forzar codificación UTF-8 en la salida estándar de Windows para evitar UnicodeEncodeError al imprimir emojis
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
import re
import os
import shutil
import tempfile

# Códigos ANSI para colores premium en consola
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
MAGENTA = "\033[35m"
BG_GREEN = "\033[42m"
BG_RED = "\033[41m"

def print_header():
    os.system("cls" if os.name == "nt" else "clear")
    print(f"{BOLD}{CYAN}" + "=" * 80)
    print(f"{BOLD}{CYAN}      📊 TASA TAB AUTOML ENGINE - SISTEMA DE CONTROL DE CALIDAD DE PRUEBAS      ")
    print(f"{BOLD}{CYAN}" + "=" * 80 + f"{RESET}\n")
    print(f"{BOLD}Ejecutando suite analítica de pruebas con validación en tiempo real...{RESET}\n")


def _normalize_pytest_args(extra_args: list[str], repo_root: str, caller_cwd: str, tests_dir: str) -> list[str]:
    """
    Normaliza argumentos CLI para pytest ejecutado desde un cwd temporal:
    - Respeta opciones con valor (-k <expr>, -m <expr>, -o <opt>, --cov <pkg>, etc.) sin confundirlas con rutas.
    - Resuelve rutas relativas existentes (incluyendo sufijos ::nodeid) a rutas absolutas.
    """
    opts_with_value = {
        "-k",
        "-m",
        "-o",
        "-c",
        "-n",
        "-p",
        "-r",
        "-W",
        "--cov",
        "--cov-report",
        "--cov-config",
        "--rootdir",
        "--basetemp",
        "--maxfail",
        "--durations",
        "--capture",
        "--tb",
        "--log-cli-level",
    }
    normalized: list[str] = []
    has_explicit_target = False
    skip_next = False

    for arg in extra_args:
        if skip_next:
            normalized.append(arg)
            skip_next = False
            continue
        if arg.startswith("-"):
            normalized.append(arg)
            if arg in opts_with_value:
                skip_next = True
            continue

        # Argumento posicional (ruta o ruta::test_name)
        path_part, sep, node_part = arg.partition("::")
        resolved_path = None
        for base in (caller_cwd, repo_root):
            candidate = os.path.abspath(os.path.join(base, path_part))
            if os.path.exists(candidate):
                resolved_path = candidate
                break

        if resolved_path is not None:
            has_explicit_target = True
            normalized.append(f"{resolved_path}{sep}{node_part}" if sep else resolved_path)
        else:
            if path_part.endswith(".py") or os.path.sep in path_part or "/" in path_part:
                has_explicit_target = True
            normalized.append(arg)

    return normalized if has_explicit_target else [tests_dir] + normalized


def run_pytest_and_parse():
    # Resolver raíz del repositorio y ejecutable Python del entorno virtual local
    caller_cwd = os.getcwd()
    repo_root = os.path.dirname(os.path.abspath(__file__))
    python_exe = "python.exe" if os.name == "nt" else "python"
    python_path = (
        os.path.join(repo_root, "venv", "Scripts", python_exe)
        if os.name == "nt"
        else os.path.join(repo_root, "venv", "bin", python_exe)
    )

    work_dir = tempfile.mkdtemp(prefix="tab_pytest_")
    cache_dir = os.path.join(work_dir, ".pytest_cache")
    mpl_dir = os.path.join(tempfile.gettempdir(), "tab_mplconfig")
    keras_dir = os.path.join(tempfile.gettempdir(), "tab_keras_home")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(keras_dir, exist_ok=True)
    tests_dir = os.path.join(repo_root, "backend", "tests")

    extra_args = sys.argv[1:]
    target_args = _normalize_pytest_args(extra_args, repo_root=repo_root, caller_cwd=caller_cwd, tests_dir=tests_dir)
    base_args = ["-m", "pytest", "-v", "--rootdir", repo_root, "-o", f"cache_dir={cache_dir}"] + target_args
    if not os.path.exists(python_path):
        python_cmd = [sys.executable] + base_args
    else:
        python_cmd = [python_path] + base_args

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repo_root
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = mpl_dir
    env["KERAS_HOME"] = keras_dir
    env["COVERAGE_FILE"] = os.path.join(work_dir, ".coverage")

    try:
        try:
            process = subprocess.Popen(
                python_cmd,
                cwd=work_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace"
            )
        except Exception as e:
            print(f"{RED}{BOLD}Error al iniciar el subproceso de pruebas: {e}{RESET}")
            return None, 1

        # Diccionario para almacenar los resultados por archivo
        # estructura: { file_path: { "passed": int, "failed": int, "error": int, "total": int } }
        results = {}
        
        # Capturar la salida en vivo para no perder la visualización interactiva de pytest
        test_pattern = re.compile(r"^(.+?)::(.+?)\s+(PASSED|FAILED|ERROR|SKIPPED)")
        
        for line in process.stdout:
            line_clean = line.strip()
            match = test_pattern.match(line_clean)
            if match:
                file_path = match.group(1)
                test_name = match.group(2)
                status = match.group(3)
                
                # Limpiar nombre del archivo de prueba para mostrar el basename más limpio
                file_name = os.path.basename(file_path)
                
                if file_name not in results:
                    results[file_name] = {"passed": 0, "failed": 0, "error": 0, "skipped": 0, "total": 0}
                    
                results[file_name]["total"] += 1
                if status == "PASSED":
                    results[file_name]["passed"] += 1
                    # Imprimir discretamente en verde en tiempo real
                    print(f"  {GREEN}✔{RESET} {file_name} -> {test_name}: {GREEN}APROBADA{RESET}")
                elif status in ("FAILED", "ERROR"):
                    results[file_name]["failed" if status == "FAILED" else "error"] += 1
                    # Imprimir discretamente en rojo en tiempo real
                    print(f"  {RED}✘{RESET} {file_name} -> {test_name}: {RED}FALLIDA/ERROR ({status}){RESET}")
                else:
                    results[file_name]["skipped"] += 1
                    print(f"  {YELLOW}⚠{RESET} {file_name} -> {test_name}: {YELLOW}OMITIDA{RESET}")
            else:
                # Imprimir otras líneas de salida de pytest (warnings, sumario, etc.) discretamente
                if any(marker in line_clean for marker in ("warning", "WARNING", "DeprecationWarning")):
                    continue # Omitir warnings en el feed principal para mantenerlo ultra limpio
                if line_clean.startswith("======="):
                    continue
                if line_clean:
                    # Omitir líneas demasiado largas para mantener la terminal limpia
                    if len(line_clean) < 100 and not line_clean.startswith("platform") and not line_clean.startswith("rootdir"):
                        print(f"  {BOLD}{line_clean}{RESET}")

        process.wait()
        return results, process.returncode
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

def print_summary_table(results):
    print(f"\n{BOLD}{CYAN}" + "=" * 80)
    print(f"{BOLD}{CYAN}              📋 REPORTE DE CUMPLIMIENTO REAL DE PRUEBAS UNITARIAS              ")
    print(f"{BOLD}{CYAN}" + "=" * 80 + f"{RESET}\n")
    
    # Cabecera de la tabla
    print(f"  {BOLD}{'Archivo de Prueba':<35} | {'Total':<6} | {'Aprobados':<9} | {'Fallados':<8} | {'Cumplimiento':<12}{RESET}")
    print(f"  " + "-" * 76)
    
    grand_total = 0
    grand_passed = 0
    grand_failed = 0
    
    for file_name, stats in sorted(results.items()):
        total = stats["total"]
        passed = stats["passed"]
        failed = stats["failed"] + stats["error"]
        
        grand_total += total
        grand_passed += passed
        grand_failed += failed
        
        # Calcular porcentaje real de cumplimiento
        compliance = (passed / total * 100) if total > 0 else 0.0
        
        color_compliance = GREEN if compliance == 100.0 else (YELLOW if compliance >= 80.0 else RED)
        color_status = GREEN if failed == 0 else RED
        
        print(f"  {file_name:<35} | {total:<6} | {passed:<9} | {failed:<8} | {color_compliance}{compliance:>10.1f}%{RESET}")
        
    print(f"  " + "-" * 76)
    
    # Calcular cumplimiento total
    total_compliance = (grand_passed / grand_total * 100) if grand_total > 0 else 0.0
    color_total_compliance = GREEN if total_compliance == 100.0 else (YELLOW if total_compliance >= 80.0 else RED)
    
    print(f"  {BOLD}{'RESUMEN GENERAL':<35} | {grand_total:<6} | {grand_passed:<9} | {grand_failed:<8} | {color_total_compliance}{total_compliance:>10.1f}%{RESET}\n")
    
    # Banner Premium de Calidad
    if grand_failed == 0 and total_compliance == 100.0:
        print(f"  {BG_GREEN}{BOLD}{' ' * 76}{RESET}")
        print(f"  {BG_GREEN}{BOLD}   🛡️  ¡CUMPLIMIENTO TOTAL GARANTIZADO - CERTIFICACIÓN DE CALIDAD 100% VERDE!   {RESET}")
        print(f"  {BG_GREEN}{BOLD}{' ' * 76}{RESET}\n")
        print(f"  {GREEN}{BOLD}Todas las pruebas pasaron de forma impecable. El AutoML Engine está listo.{RESET}\n")
    else:
        print(f"  {BG_RED}{BOLD}{' ' * 76}{RESET}")
        print(f"  {BG_RED}{BOLD}   🚨 ADVERTENCIA: EXISTEN FALLAS EN LA SUITE DE SOFTWARE DE PRODUCCIÓN   {RESET}")
        print(f"  {BG_RED}{BOLD}{' ' * 76}{RESET}\n")
        print(f"  {RED}{BOLD}Por favor, revisa el log detallado de arriba para corregir las regresiones.{RESET}\n")

def print_compliance_audit_table():
    """Ejecuta y muestra la validación automática de cumplimiento y auditoría de mejores prácticas."""
    repo_root = os.path.dirname(os.path.abspath(__file__))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    try:
        from backend.services.compliance_service import run_compliance_audit

        audit = run_compliance_audit()
    except Exception as exc:
        print(f"  {RED}{BOLD}Error ejecutando auditoría de cumplimiento: {exc}{RESET}\n")
        return False

    print(f"{BOLD}{CYAN}" + "=" * 80)
    print(f"{BOLD}{CYAN}       🛡️  VALIDACIÓN DE CUMPLIMIENTO Y AUDITORÍA DE MEJORES PRÁCTICAS       ")
    print(f"{BOLD}{CYAN}" + "=" * 80 + f"{RESET}\n")
    print(f"  {BOLD}{'Código':<10} | {'Dominio':<36} | {'Estado':<10}{RESET}")
    print(f"  " + "-" * 76)
    for item in audit["checks"]:
        st_color = GREEN if item["passed"] else RED
        print(f"  {item['id']:<10} | {item['category']:<36} | {st_color}{item['status']:<10}{RESET}")
    print(f"  " + "-" * 76)
    pct_color = GREEN if audit["overall_passed"] else RED
    print(
        f"  {BOLD}{'ÍNDICE DE AUDITORÍA INTEGRAL':<49} | {pct_color}{audit['passed_checks']}/{audit['total_checks']} ({audit['compliance_pct']:.1f}%){RESET}\n"
    )
    return bool(audit["overall_passed"])


if __name__ == "__main__":
    print_header()
    results, returncode = run_pytest_and_parse()
    if results:
        print_summary_table(results)
    else:
        print(f"{RED}{BOLD}No se pudieron recolectar resultados de pruebas.{RESET}")
    audit_ok = print_compliance_audit_table()
    if not audit_ok and returncode == 0:
        returncode = 1
    sys.exit(returncode)

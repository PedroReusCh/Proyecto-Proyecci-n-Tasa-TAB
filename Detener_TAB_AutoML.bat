@echo off
setlocal enabledelayedexpansion
title Detener Plataforma TAB AutoML v3.1
color 0C
echo ====================================================================
echo      DETENIENDO SERVIDORES DE TAB AUTOML v3.1
echo ====================================================================
echo.

call :StopPort 8000 "Backend (python.exe / uvicorn)" python.exe uvicorn.exe
call :StopPort 5173 "Frontend (node.exe)" node.exe

echo.
echo --------------------------------------------------------------------
echo [OK] Revision y cierre ordenado de servidores locales completado.
echo.
echo ====================================================================
timeout /t 3 >nul
exit /b 0

:StopPort
set "PORT=%~1"
set "LABEL=%~2"
set "PROC1=%~3"
set "PROC2=%~4"
echo [*] Buscando procesos activos en el puerto %PORT% (%LABEL%)...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    for /f "tokens=1 delims=," %%p in ('tasklist /fi "PID eq %%a" /fo csv /nh 2^>nul') do (
        set "IMG=%%~p"
        set "ALLOWED=0"
        if /i "!IMG!"=="%PROC1%" set "ALLOWED=1"
        if not "%PROC2%"=="" if /i "!IMG!"=="%PROC2%" set "ALLOWED=1"
        if "!ALLOWED!"=="1" (
            echo [!] Solicitando cierre ordenado de !IMG! en puerto %PORT% ^(PID %%a^)...
            taskkill /pid %%a >nul 2>&1
            timeout /t 2 /nobreak >nul
            tasklist /fi "PID eq %%a" /nh 2>nul | findstr /c:"%%a" >nul
            if not errorlevel 1 (
                echo [!] Proceso !IMG! ^(PID %%a^) sigue activo; aplicando cierre forzado...
                taskkill /f /pid %%a >nul 2>&1
            )
        ) else (
            echo [i] Omitiendo PID %%a ^(!IMG!^) por no corresponder a %PROC1%/%PROC2%.
        )
    )
)
exit /b 0

@echo off
title Detener Plataforma TAB AutoML v3.0
color 0C
echo ====================================================================
echo      DETENIENDO SERVIDORES DE TAB AUTOML v3.0
echo ====================================================================
echo.

echo [*] Buscando procesos activos en el puerto 8000 (Backend)...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr /r /c:":8000 *LISTENING"') do (
    echo [!] Deteniendo proceso en puerto 8000 (PID %%a)...
    taskkill /f /pid %%a >nul 2>&1
)

echo [*] Buscando procesos activos en el puerto 5173 (Frontend)...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr /r /c:":5173 *LISTENING"') do (
    echo [!] Deteniendo proceso en puerto 5173 (PID %%a)...
    taskkill /f /pid %%a >nul 2>&1
)

echo.
echo --------------------------------------------------------------------
echo [OK] Todos los servidores locales han sido cerrados con exito.
echo.
echo ====================================================================
timeout /t 3 >nul

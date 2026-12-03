@echo off
title Iniciar Plataforma TAB AutoML v3.1
color 0B
echo ====================================================================
echo      INICIANDO PLATAFORMA DE PROYECCION TASA TAB AUTOML v3.1
echo ====================================================================
echo.
echo [*] Este script levantara de forma automatica ambos servidores 
echo     y abrira la interfaz en tu navegador predeterminado.
echo [*] No requiere permisos de administrador.
echo [!] IMPORTANTE: Si experimentas problemas de conexion o errores,
echo     ejecuta primero "Detener_TAB_AutoML.bat" para limpiar los puertos.
echo.
echo --------------------------------------------------------------------

:: 1. Iniciar el Backend (FastAPI) de forma paralela en su propia ventana
::    (TAB_API_KEY es opcional y no se exige en arranque local)
echo [1/3] Levantando servidor Backend (FastAPI) en el puerto 8000...
start "TAB Backend - FastAPI" cmd /k "cd /d "%~dp0" && set PYTHONPATH=%~dp0&& set PYTHONHASHSEED=42&& set TAB_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173&& venv\Scripts\activate.bat && uvicorn backend.main:app --port 8000"

:: 2. Iniciar el Frontend (React + Vite) de forma paralela en su propia ventana
echo [2/3] Levantando servidor Frontend (React) en el puerto 5173...
start "TAB Frontend - React" cmd /k "cd /d "%~dp0frontend" && npm run dev"

:: Esperar 3 segundos para garantizar que los servidores comiencen a escuchar
echo [3/3] Inicializando conexiones y abriendo navegador...
timeout /t 3 /nobreak >nul

:: 3. Abrir el navegador web predeterminado del sistema en la url local
start http://localhost:5173

echo.
echo ====================================================================
echo   INICIADO CON EXITO. Puedes minimizar las ventanas de consola.
echo   (Nota: Si alguna ventana se queda con un error, podras ver el log)
echo ====================================================================
timeout /t 5 >nul

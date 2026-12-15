@echo off
setlocal
cd /d "%~dp0"
title Avatar Cam 3D

rem ---- First run: make a private Python environment in the .venv folder ----
if exist ".venv\Scripts\python.exe" goto install
echo First run: setting things up. This takes a minute or two and only happens once.
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m venv .venv
) else (
    python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Python was not found.
    echo Install it from https://www.python.org/downloads/ and tick
    echo "Add python.exe to PATH" during setup, then double-click run.bat again.
    pause
    exit /b 1
)

rem ---- Install / update the packages when requirements.txt changes ----
:install
fc /b requirements.txt ".venv\installed.txt" >nul 2>nul
if %errorlevel%==0 goto run
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Installing the packages failed - see the messages above.
    pause
    exit /b 1
)
copy /y requirements.txt ".venv\installed.txt" >nul

rem ---- Start ----
:run
".venv\Scripts\python.exe" avatar_cam.py %*
if errorlevel 1 pause

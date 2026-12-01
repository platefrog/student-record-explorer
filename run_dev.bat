@echo off
chcp 65001 > nul
cd /d "%~dp0"
set PYTHONUTF8=1
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Creating the project virtual environment...
    py -3.14 -m venv .venv
    if errorlevel 1 goto :error
)

rem Reuse a successfully installed environment; no network on normal starts.
if /i "%~1"=="--repair" goto :install
if not exist ".venv\requirements.installed.txt" goto :install
fc /b requirements.txt ".venv\requirements.installed.txt" > nul 2>&1
if errorlevel 1 goto :install
goto :launch

:install
echo [Setup] Installing project dependencies using verified HTTPS...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :error
copy /y requirements.txt ".venv\requirements.installed.txt" > nul
if errorlevel 1 goto :error

:launch
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless=false --server.address=127.0.0.1 --browser.serverAddress=127.0.0.1 --server.fileWatcherType=none --browser.gatherUsageStats=false
if errorlevel 1 goto :error
goto :end

:error
echo.
echo Failed to start StudentRecord Explorer.
echo For missing or broken packages, run: run_dev.bat --repair
echo For certificate failures during installation, use your school's approved CA bundle via PIP_CERT.
echo Do not disable TLS verification.

:end
pause

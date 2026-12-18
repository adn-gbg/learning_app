@echo off
rem Starts Focus Path and opens it in your browser. Close this window to stop it.
cd /d "%~dp0"

rem Set up the Python environment on the first run, or if it is broken.
".venv\Scripts\python.exe" -m flask --version >nul 2>nul
if errorlevel 1 (
    echo First run: setting up the Python environment, this takes a minute...
    if exist ".venv" rmdir /s /q ".venv"
    where uv >nul 2>nul
    if not errorlevel 1 (
        uv venv .venv
        rem copy mode: hard links do not work inside OneDrive folders
        uv pip install --link-mode=copy --python .venv\Scripts\python.exe -r requirements.txt
    ) else (
        python -m venv .venv
        ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    )
    ".venv\Scripts\python.exe" -m flask --version >nul 2>nul
    if errorlevel 1 (
        echo.
        echo Could not set up Python. Install Python 3.11 or newer, or uv, and run this again.
        pause
        exit /b 1
    )
)

rem open the browser a moment after the server starts
if not defined FOCUS_PATH_NO_BROWSER start "" /min cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:5000"

echo Focus Path is running at http://127.0.0.1:5000  (close this window to stop it)
".venv\Scripts\python.exe" -X utf8 -m flask --app app run --host 127.0.0.1 --port 5000
pause

@echo off
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY%" set "PY=py"
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (echo Install failed. & pause & exit /b 1)
"%PY%" -m streamlit run streamlit_app.py
pause

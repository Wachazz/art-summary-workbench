@echo off
rem Usage: RUN_CLINIC.bat "C:\secure folder\output\art_clinic_records.csv"
rem Run RUN_APP.bat once first so the packages are installed.
if "%~1"=="" (echo Give the path to art_clinic_records.csv & pause & exit /b 1)
set "ART_RECORDS=%~f1"
if not exist "%ART_RECORDS%" (echo File not found & pause & exit /b 1)
set "ART_STUDY_DIR=%~dp1study"
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY%" set "PY=py"
"%PY%" -m streamlit run streamlit_app.py --server.address localhost --browser.gatherUsageStats false
pause

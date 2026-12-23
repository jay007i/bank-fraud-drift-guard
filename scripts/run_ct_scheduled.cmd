@echo off
setlocal

cd /d "%~dp0.."

if errorlevel 1 exit /b 1

if not exist "reports\retrain" mkdir "reports\retrain"

echo. >> "reports\retrain\ct_schedule.log"

echo [%date% %time%] CT started >> "reports\retrain\ct_schedule.log"

".venv\Scripts\python.exe" -u -m src.retrain.run_ct >> "reports\retrain\ct_schedule.log" 2>&1

set "EXIT_CODE=%ERRORLEVEL%"

echo [%date% %time%] CT exit code: %EXIT_CODE% >> "reports\retrain\ct_schedule.log"

exit /b %EXIT_CODE%
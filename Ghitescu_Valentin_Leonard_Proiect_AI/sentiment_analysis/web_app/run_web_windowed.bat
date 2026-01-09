@echo off
REM run_web_windowed.bat — starts Streamlit in a new window (wrapper for PowerShell script)
set SCRIPT_DIR=%~dp0
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%run_web_windowed.ps1"
pause

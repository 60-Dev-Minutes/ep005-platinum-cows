@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title EP005 training
if not exist ".venv\Scripts\python.exe" goto :nosetup
set "PYTHONUTF8=1"
.venv\Scripts\python.exe windows\run.py %*
goto :end
:nosetup
echo  Please double-click 1_setup.bat first.
:end
echo.
pause

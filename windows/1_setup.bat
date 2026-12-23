@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title EP005 set-up
echo.
echo  EP005 set-up. This takes 10 to 20 minutes, mostly downloading.
echo  Everything goes into this folder. Nothing else on the PC is changed.
echo.
if not exist "windows\uv.exe" goto :notunzipped
where nvidia-smi >nul 2>nul
if errorlevel 1 goto :nodriver
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
set "UV_PYTHON_INSTALL_DIR=%CD%\.python"
set "UV_CACHE_DIR=%CD%\.uv-cache"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_NO_CONFIG=1"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" goto :libraries
windows\uv.exe venv --python 3.12 .venv
if errorlevel 1 goto :failed
:libraries
windows\uv.exe pip install --python .venv\Scripts\python.exe --torch-backend cu132 -r windows\requirements.txt
if errorlevel 1 goto :failed
echo.
echo  Libraries installed. Checking this PC against the Mac, about 3 minutes.
.venv\Scripts\python.exe windows\check.py
if errorlevel 1 goto :failed
echo.
echo  Ready. Now double-click 2_train.bat
goto :end
:notunzipped
echo  Please unzip the whole package first, then start this file from the unzipped folder.
goto :end
:nodriver
echo  No NVIDIA driver found. Install it from https://www.nvidia.com/drivers, restart the PC,
echo  then double-click this file again.
goto :end
:failed
echo.
echo  Not ready yet. The lines above say why. You can double-click this file again at any time.
:end
echo.
pause

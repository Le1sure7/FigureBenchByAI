@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto :setup
if exist ".venv\Lib\site-packages\psd_tools\__init__.py" goto :start
:setup
    where uv >nul 2>nul || goto :setup_failed
    uv sync --locked --no-dev --python 3.12 --no-python-downloads || goto :setup_failed
:start
".venv\Scripts\python.exe" -m photo_workbench %*
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
:setup_failed
echo Unable to start. See README.md for setup.
pause
exit /b 1

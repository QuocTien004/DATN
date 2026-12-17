@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    "%VIRTUAL_ENV%\Scripts\python.exe" -c "import numpy,PIL,torch,metadrive" 2>nul && (
        "%VIRTUAL_ENV%\Scripts\python.exe" scripts\demo_studio.py %*
        goto finish
    )
)
if exist ".venv-live\Scripts\python.exe" (
    ".venv-live\Scripts\python.exe" scripts\demo_studio.py %*
    goto finish
)
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -c "import numpy,PIL,torch,metadrive" 2>nul && (
        "venv\Scripts\python.exe" scripts\demo_studio.py %*
        goto finish
    )
)
if not exist ".venv-ui\Scripts\python.exe" (
    py -3.10 -m venv .venv-ui || goto failed
)
".venv-ui\Scripts\python.exe" -c "import numpy,PIL" 2>nul
if errorlevel 1 (
    if exist ".tools\studio-wheels\*.whl" (
        ".venv-ui\Scripts\python.exe" -m pip install --no-index --find-links .tools\studio-wheels numpy Pillow PyYAML || goto failed
    ) else (
        ".venv-ui\Scripts\python.exe" -m pip install -r requirements-studio.txt || goto failed
    )
)
".venv-ui\Scripts\python.exe" scripts\demo_studio.py %*
:finish
if errorlevel 1 goto failed
exit /b 0
:failed
echo Cannot open c23 Studio. Check Python 3.10 x64 and docs\DEMO_STUDIO.md.
pause
exit /b 1

@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

title Ollama GUI - Offline Launcher

echo ============================================================
echo  OLLAMA GUI - OFFLINE STARTUP
echo ============================================================
echo.

set "ROOT=%~dp0"
set "PYTHON=%ROOT%runtime\python\python.exe"
set "OLLAMA_MODELS=%ROOT%ollama\models"
set "OLLAMA_HOST=127.0.0.1:11434"
set "OLLAMA_KEEP_ALIVE=0"
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONNOUSERSITE=1"

rem Оптимизация памяти Ollama (документация Ollama: OLLAMA_FLASH_ATTENTION, OLLAMA_KV_CACHE_TYPE, OLLAMA_NUM_PARALLEL).
rem Значения пользователя не затираются; действуют, только если Ollama запускается этим скриптом.
if not defined OLLAMA_FLASH_ATTENTION set "OLLAMA_FLASH_ATTENTION=1"
if not defined OLLAMA_KV_CACHE_TYPE set "OLLAMA_KV_CACHE_TYPE=q8_0"
if not defined OLLAMA_NUM_PARALLEL set "OLLAMA_NUM_PARALLEL=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONNOUSERSITE=1"
rem Find Ollama only inside this portable package.
set "OLLAMA_EXE="
if exist "%ROOT%ollama\ollama.exe" set "OLLAMA_EXE=%ROOT%ollama\ollama.exe"
if not defined OLLAMA_EXE if exist "%ROOT%ollama.exe" set "OLLAMA_EXE=%ROOT%ollama.exe"
if not defined OLLAMA_EXE if exist "%ROOT%ollama\bin\ollama.exe" set "OLLAMA_EXE=%ROOT%ollama\bin\ollama.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Portable Python not found:
    echo         %PYTHON%
    echo Run 01_PREPARE_ONLINE.bat on an Internet-connected PC first.
    pause
    exit /b 1
)

if not defined OLLAMA_EXE (
    echo [ERROR] Local ollama.exe was not found.
    echo Checked:
    echo   %ROOT%ollama\ollama.exe
    echo   %ROOT%ollama.exe
    echo   %ROOT%ollama\bin\ollama.exe
    echo.
    echo Put the Ollama executable inside the offline package.
    pause
    exit /b 1
)

if not exist "%OLLAMA_MODELS%\manifests" (
    echo [WARNING] Ollama model manifests directory was not found:
    echo           %OLLAMA_MODELS%\manifests
    echo Ollama can start, but no locally downloaded models may be available.
    echo.
)

set "PATH=%ROOT%runtime\python;%ROOT%ollama;%ROOT%ollama\bin;%PATH%"

echo [1/4] Portable paths
echo   Python:        %PYTHON%
echo   Ollama:        %OLLAMA_EXE%
echo   Ollama models: %OLLAMA_MODELS%
echo   Ollama host:   %OLLAMA_HOST%
echo.

echo [3/4] Starting/checking local Ollama...
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $uri='http://127.0.0.1:11434/api/version'; $localExe=$env:OLLAMA_EXE; try { $v=Invoke-RestMethod -Uri $uri -TimeoutSec 2; Write-Host ('[WARNING] Ollama API is already responding: '+$v.version); Write-Host '[WARNING] Existing server is being reused. Close other Ollama instances before launching if you need to guarantee the portable model directory.' -ForegroundColor Yellow } catch { Write-Host ('Starting portable Ollama: '+$localExe); $p=Start-Process -FilePath $localExe -ArgumentList 'serve' -PassThru -WindowStyle Hidden; $ready=$false; for($i=0;$i -lt 45;$i++){ Start-Sleep -Seconds 2; try { $v=Invoke-RestMethod -Uri $uri -TimeoutSec 2; $ready=$true; break } catch {}; if($p.HasExited){ throw ('Portable Ollama exited with code '+$p.ExitCode) } }; if(-not $ready){ throw 'Ollama API did not become ready at 127.0.0.1:11434' }; Write-Host ('[OK] Portable Ollama API: '+$v.version) -ForegroundColor Green }; $tags=Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 5; $names=@($tags.models | ForEach-Object {$_.name}); if($names.Count -eq 0){ Write-Host '[WARNING] Ollama API is running, but no models are listed.' -ForegroundColor Yellow } else { Write-Host '[OK] Available Ollama models:' -ForegroundColor Green; $names | ForEach-Object { Write-Host ('  - '+$_) } }; foreach($required in @('qwen3:8b','bge-m3')){ if($names -contains $required){ Write-Host ('[OK] '+$required) -ForegroundColor Green } else { Write-Host ('[WARNING] Model tag not found: '+$required) -ForegroundColor Yellow } }"
if errorlevel 1 (
    echo [ERROR] Ollama startup or API check failed.
    pause
    exit /b 1
)

echo.
echo [4/4] Starting Ollama GUI...
echo ============================================================
echo  GUI: http://127.0.0.1:8765
echo  Ollama API: %OLLAMA_HOST%
echo  Press Ctrl+C in this window to stop the GUI.
echo ============================================================
echo.

"%PYTHON%" app.py
set "APP_EXIT=%ERRORLEVEL%"

if not "%APP_EXIT%"=="0" (
    echo.
    echo [ERROR] Application exited with code %APP_EXIT%.
    echo Check data\app.log
    pause
)

exit /b %APP_EXIT%

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $PSScriptRoot
$Log = Join-Path $PSScriptRoot 'prepare_online.log'
Start-Transcript -Path $Log -Append | Out-Null

function Download-File([string]$Url, [string]$Path) {
    $dir = Split-Path -Parent $Path
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    if (Test-Path $Path) { Remove-Item $Path -Force }
    Write-Host "Загрузка: $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Path -UseBasicParsing
    if (!(Test-Path $Path) -or (Get-Item $Path).Length -lt 1024) {
        throw "Загрузка не удалась или файл слишком мал: $Path"
    }
}
function Invoke-Python([string[]]$PyArgs) {
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "Ошибка Python/pip, код $LASTEXITCODE: $($PyArgs -join ' ')" }
}

try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
        throw 'Этот комплект рассчитан на Windows x64 (AMD64), не ARM64.'
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $Root 'installers'), (Join-Path $Root 'runtime'), (Join-Path $Root 'ollama\models'), (Join-Path $Root 'tessdata') | Out-Null

    # 1. Portable Python 3.13 x64.
    $PythonZip = Join-Path $Root 'installers\python-3.13.17-embed-amd64.zip'
    Download-File 'https://www.python.org/ftp/python/3.13.17/python-3.13.17-embed-amd64.zip' $PythonZip
    $PythonDir = Join-Path $Root 'runtime\python'
    if (Test-Path $PythonDir) { Remove-Item $PythonDir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null
    Expand-Archive -LiteralPath $PythonZip -DestinationPath $PythonDir -Force
    $Pth = Join-Path $PythonDir 'python313._pth'
    if (!(Test-Path $Pth)) { throw 'В portable Python не найден python313._pth.' }
    $pthText = [IO.File]::ReadAllText($Pth)
    if ($pthText -notmatch '(?m)^Lib\\site-packages\s*$') { $pthText += "`r`nLib\site-packages" }
    $pthText = $pthText -replace '(?m)^#\s*import site\s*$', 'import site'
    if ($pthText -notmatch '(?m)^import site\s*$') { $pthText += "`r`nimport site" }
    [IO.File]::WriteAllText($Pth, $pthText, [Text.Encoding]::ASCII)
    New-Item -ItemType Directory -Force -Path (Join-Path $PythonDir 'Lib\site-packages') | Out-Null

    $GetPip = Join-Path $Root 'installers\get-pip.py'
    Download-File 'https://bootstrap.pypa.io/get-pip.py' $GetPip
    $Python = Join-Path $PythonDir 'python.exe'
    Invoke-Python @($GetPip, '--no-warn-script-location')
    Invoke-Python @('-m', 'pip', 'install', '--upgrade', 'pip', '--no-warn-script-location')

    # 2. PyTorch CUDA 12.6 для RTX 3060 Ti (Ampere). При ошибке — CPU fallback.
    Write-Host 'Установка PyTorch CUDA 12.6...'
    & $Python -m pip install 'torch==2.14.1' --index-url 'https://download.pytorch.org/whl/cu126' --extra-index-url 'https://pypi.org/simple' --no-warn-script-location
    if ($LASTEXITCODE -ne 0) {
        Write-Warning 'CUDA wheel не установился. Переключаюсь на CPU-сборку PyTorch.'
        & $Python -m pip install 'torch==2.14.1' --index-url 'https://download.pytorch.org/whl/cpu' --extra-index-url 'https://pypi.org/simple' --no-warn-script-location
        if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить ни CUDA-, ни CPU-сборку PyTorch.' }
    }

    # 3. Основные зависимости GUI + локальный reranker.
    Invoke-Python @('-m', 'pip', 'install', '-r', (Join-Path $Root 'requirements.txt'), '-r', (Join-Path $Root 'requirements-reranker.txt'), '--no-warn-script-location')
    Invoke-Python @('-c', 'import numpy, PIL, fitz, openpyxl, torch, transformers, sentencepiece, safetensors; print("Python runtime OK"); print("torch:", torch.__version__); print("CUDA available:", torch.cuda.is_available()); print("transformers:", transformers.__version__)')
    Invoke-Python @('-m', 'pip', 'freeze') | Set-Content -Encoding UTF8 (Join-Path $Root 'runtime\packages-lock.txt')

    # 4. Ollama installer + two model tags used by the project.
    $OllamaInstaller = Join-Path $Root 'installers\OllamaSetup.exe'
    Download-File 'https://ollama.com/download/OllamaSetup.exe' $OllamaInstaller
    $OllamaCmd = Get-Command 'ollama.exe' -ErrorAction SilentlyContinue
    $OllamaExe = if ($OllamaCmd) { $OllamaCmd.Source } else { Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe' }
    if (!(Test-Path $OllamaExe)) {
        Write-Host 'Устанавливаю Ollama на текущий онлайн-ПК, чтобы скачать модели...'
        $p = Start-Process -FilePath $OllamaInstaller -ArgumentList '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES' -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "Установщик Ollama завершился с кодом $($p.ExitCode)." }
        $OllamaExe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    }
    if (!(Test-Path $OllamaExe)) { throw 'Не найден ollama.exe после установки.' }

    $env:OLLAMA_MODELS = Join-Path $Root 'ollama\models'
    $env:OLLAMA_HOST = '127.0.0.1:11487'
    $env:OLLAMA_KEEP_ALIVE = '0'
    $server = $null
    try {
        Write-Host 'Запускаю изолированный Ollama server для формирования переносимого каталога моделей...'
        $server = Start-Process -FilePath $OllamaExe -ArgumentList 'serve' -PassThru -WindowStyle Hidden
        $ready = $false
        for ($i = 0; $i -lt 90; $i++) {
            Start-Sleep -Seconds 2
            try { Invoke-RestMethod -Uri 'http://127.0.0.1:11487/api/version' -TimeoutSec 3 | Out-Null; $ready = $true; break } catch { }
            if ($server.HasExited) { throw 'Ollama server завершился до запуска API.' }
        }
        if (-not $ready) { throw 'Ollama API не поднялся на 127.0.0.1:11487.' }
        foreach ($tag in @('qwen3:8b', 'bge-m3')) {
            Write-Host "Загрузка модели Ollama: $tag"
            & $OllamaExe pull $tag
            if ($LASTEXITCODE -ne 0) { throw "Не удалось скачать модель Ollama: $tag" }
        }
        if (!(Test-Path (Join-Path $env:OLLAMA_MODELS 'manifests'))) { throw 'После загрузки не найден каталог manifests Ollama.' }
    }
    finally {
        if ($server -and !$server.HasExited) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
    }

    # 5. Tesseract installer + eng/rus/osd language data.
    $TessInstaller = Join-Path $Root 'installers\tesseract-ocr-w64-setup-5.5.3.20260724.exe'
    Download-File 'https://github.com/tesseract-ocr/tesseract/releases/download/5.5.3/tesseract-ocr-w64-setup-5.5.3.20260724.exe' $TessInstaller
    foreach ($lang in @('eng', 'rus', 'osd')) {
        Download-File "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/$lang.traineddata" (Join-Path $Root "tessdata\$lang.traineddata")
    }

    # 6. Microsoft VC++ runtime — нужен нативным Python/PyTorch DLL на чистой Windows.
    Download-File 'https://aka.ms/vs/17/release/vc_redist.x64.exe' (Join-Path $Root 'installers\vc_redist.x64.exe')

    $summary = @(
        'OFFLINE PACKAGE PREPARED',
        ('Prepared: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')),
        'Target: Windows 10/11 x64',
        'Python: 3.13.17 embeddable x64',
        'PyTorch: 2.14.1 CUDA 12.6 preferred; CPU fallback if CUDA wheel install failed',
        'Ollama models: qwen3:8b, bge-m3',
        'Tesseract: 5.5.3.20260724 + eng/rus/osd tessdata',
        'BAAI/bge-reranker-v2-m3: intentionally not included; download full model repository separately.'
    )
    $summary | Set-Content -Encoding UTF8 (Join-Path $Root 'OFFLINE_READY.txt')
    Write-Host ''
    Write-Host 'ПОДГОТОВКА УСПЕШНО ЗАВЕРШЕНА.' -ForegroundColor Green
    Write-Host 'Проверьте OFFLINE_READY.txt, затем запустите PACK_FOR_OFFLINE.bat.'
}
catch {
    Write-Error $_
    exit 1
}
finally {
    Stop-Transcript | Out-Null
}

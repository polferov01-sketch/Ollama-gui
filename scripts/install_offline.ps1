$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $PSScriptRoot
$Log = Join-Path $PSScriptRoot 'install_offline.log'
Start-Transcript -Path $Log -Append | Out-Null

function Run-ElevatedInstaller([string]$File, [string]$InstallerArgs) {
    if (!(Test-Path $File)) { throw "Не найден установщик: $File" }
    $p = Start-Process -FilePath $File -ArgumentList $InstallerArgs -Verb RunAs -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "Установщик завершился с кодом $($p.ExitCode): $File" }
}

try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
        throw 'Этот комплект рассчитан на Windows x64 (AMD64).'
    }
    if (!(Test-Path (Join-Path $Root 'runtime\python\python.exe'))) { throw 'Не найден portable Python. Архив подготовлен не полностью.' }
    if (!(Test-Path (Join-Path $Root 'ollama\models\manifests'))) { throw 'Не найдены модели Ollama в пакете.' }

    # VC++ runtime — системная зависимость для нативных DLL.
    $vcInstalled = $false
    foreach ($key in @('HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64')) {
        try { $v = Get-ItemProperty $key -ErrorAction Stop; if ($v.Installed -eq 1) { $vcInstalled = $true } } catch { }
    }
    if (-not $vcInstalled) {
        Write-Host 'Устанавливаю Microsoft Visual C++ Redistributable (потребуется подтверждение UAC)...'
        Run-ElevatedInstaller (Join-Path $Root 'installers\vc_redist.x64.exe') '/install /quiet /norestart'
    }

    # Ollama устанавливается в профиль пользователя; системный PATH не требуется для модели.
    $ollamaExe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (!(Test-Path $ollamaExe)) {
        Write-Host 'Устанавливаю Ollama (потребуется подтверждение UAC)...'
        $p = Start-Process -FilePath (Join-Path $Root 'installers\OllamaSetup.exe') -ArgumentList '/VERYSILENT /NORESTART /SUPPRESSMSGBOXES' -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "Установщик Ollama завершился с кодом $($p.ExitCode)." }
    }

    # Копируем только подготовленный каталог моделей в стандартное место Ollama.
    $sourceModels = Join-Path $Root 'ollama\models'
    $targetModels = Join-Path $env:USERPROFILE '.ollama\models'
    New-Item -ItemType Directory -Force -Path $targetModels | Out-Null
    Copy-Item -Path (Join-Path $sourceModels '*') -Destination $targetModels -Recurse -Force

    # Tesseract и языковые данные. Установка требует прав администратора.
    $tessDir = Join-Path $env:ProgramFiles 'Tesseract-OCR'
    $tessExe = Join-Path $tessDir 'tesseract.exe'
    if (!(Test-Path $tessExe)) {
        Write-Host 'Устанавливаю Tesseract OCR (потребуется подтверждение UAC)...'
        $tessInstaller = Join-Path $Root 'installers\tesseract-ocr-w64-setup-5.5.3.20260724.exe'
        Run-ElevatedInstaller $tessInstaller "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR=`"$tessDir`""
    }
    $tessData = Join-Path $tessDir 'tessdata'
    New-Item -ItemType Directory -Force -Path $tessData | Out-Null
    foreach ($lang in @('eng', 'rus', 'osd')) {
        $source = Join-Path $Root "tessdata\$lang.traineddata"
        if (!(Test-Path $source)) { throw "Не найден языковой файл Tesseract: $source" }
        Copy-Item $source (Join-Path $tessData "$lang.traineddata") -Force
    }

    $done = @(
        'Offline installation completed.',
        ('Installed: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')),
        ('Tesseract: ' + $tessExe),
        ('Ollama model store: ' + $targetModels),
        'Start application with 03_START_GUI.bat.'
    )
    $done | Set-Content -Encoding UTF8 (Join-Path $Root 'OFFLINE_INSTALL_COMPLETE.txt')
    Write-Host 'ОФФЛАЙН-УСТАНОВКА ЗАВЕРШЕНА.' -ForegroundColor Green
}
catch {
    Write-Error $_
    exit 1
}
finally {
    Stop-Transcript | Out-Null
}

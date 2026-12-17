# Build the one-folder Windows app and zip it.
#   powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
# Needs: Python 3.11 (the "py" launcher), internet access for packages and
# Oemer's models. Output: dist\sheet-music-visualizer\ and
# dist\sheet-music-visualizer-win64.zip
param(
    [string]$PythonVersion = "3.11",
    [string]$Venv = ".venv-build"
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    Write-Host "> $Exe $($Arguments -join ' ')"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path "$Venv\Scripts\python.exe")) {
    Invoke-Checked "py" @("-$PythonVersion", "-m", "venv", $Venv)
}
$py = (Resolve-Path "$Venv\Scripts\python.exe").Path

Invoke-Checked $py @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Checked $py @("-m", "pip", "install", "-e", ".")
# Oemer without its own dependency list (it pulls an onnxruntime that cannot
# load its model); its real dependencies are pinned in pyproject.toml.
Invoke-Checked $py @("-m", "pip", "install", "--no-deps", "-r", "requirements-oemer.txt")
Invoke-Checked $py @("-m", "pip", "install", "pyinstaller>=6.6")

# Ship Oemer's models inside the app instead of downloading on first run.
Invoke-Checked $py @("-c", "from smv.omr import ensure_oemer_checkpoints; ensure_oemer_checkpoints()")

Invoke-Checked $py @("-m", "PyInstaller", "smv.spec", "--noconfirm", "--clean")

$app = "dist\sheet-music-visualizer"
Invoke-Checked "$app\sheet-music-visualizer.exe" @("--version")

$zip = "dist\sheet-music-visualizer-win64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $app -DestinationPath $zip
$size = "{0:N0} MB" -f ((Get-Item $zip).Length / 1MB)
Write-Host "Built $app and $zip ($size)"

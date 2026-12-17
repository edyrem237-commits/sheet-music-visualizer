# Build the one-folder Windows app and zip it.
#   powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
# Needs: Python 3.11 (the "py" launcher) and internet access for packages,
# Oemer's models, fluidsynth (GitHub release) and the piano SoundFont (FreePats).
# ffmpeg comes from the imageio-ffmpeg package. Output: dist\sheet-music-visualizer\ and
# dist\sheet-music-visualizer-win64.zip
# GPU edition (NVIDIA, CUDA 12 + cuDNN 9 installed on the PC, not bundled):
#   scripts\build_exe.ps1 -Edition gpu   -> dist\sheet-music-visualizer-gpu-win64.zip
param(
    [ValidateSet("cpu", "gpu")]
    [string]$Edition = "cpu",
    [string]$PythonVersion = "3.11",
    [string]$Venv = ".venv-build",
    # FreePats "Upright Piano KW", CC0 1.0 (public domain dedication)
    [string]$SoundFontUrl = "https://freepats.zenvoid.org/Piano/UprightPianoKW/UprightPianoKW-SF2-20220221.7z"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is very slow with a progress bar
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
# onnxruntime and onnxruntime-gpu both install the "onnxruntime" module, so
# only one may be present; reinstall the wanted one so its files are complete.
$other = if ($Edition -eq "gpu") { "onnxruntime" } else { "onnxruntime-gpu" }
$want = if ($Edition -eq "gpu") { "onnxruntime-gpu==1.19.2" } else { "onnxruntime==1.19.2" }
& $py -c "import sys, importlib.metadata as m; sys.exit(0 if any(d.metadata['Name'] == sys.argv[1] for d in m.distributions()) else 1)" $other
if ($LASTEXITCODE -eq 0) { Invoke-Checked $py @("-m", "pip", "uninstall", "-y", $other) }
Invoke-Checked $py @("-m", "pip", "install", "--force-reinstall", "--no-deps", $want)
Invoke-Checked $py @("-m", "pip", "install", "pyinstaller>=6.6")

# ---- Bundled tools: fluidsynth + piano SoundFont into vendor\ (see smv.spec)
$vendor = "vendor"
foreach ($d in "fluidsynth\bin", "soundfonts", "licenses", "downloads") {
    New-Item -ItemType Directory -Force (Join-Path $vendor $d) | Out-Null
}
$headers = @{ "User-Agent" = "smv-build" }
if ($env:GITHUB_TOKEN) { $headers["Authorization"] = "Bearer $env:GITHUB_TOKEN" }

if (-not (Test-Path "$vendor\fluidsynth\bin\fluidsynth.exe")) {
    $rel = Invoke-RestMethod "https://api.github.com/repos/FluidSynth/fluidsynth/releases/latest" -Headers $headers
    $asset = $rel.assets | Where-Object { $_.name -like "*win10-x64*.zip" } |
        Sort-Object { $_.name -notlike "*cpp11*" } | Select-Object -First 1
    if (-not $asset) { throw "No Windows x64 zip in FluidSynth release $($rel.tag_name)" }
    Write-Host "Downloading fluidsynth $($rel.tag_name): $($asset.name)"
    $zip = "$vendor\downloads\$($asset.name)"
    Invoke-WebRequest $asset.browser_download_url -OutFile $zip
    $tmp = "$vendor\downloads\fluidsynth"
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    Expand-Archive $zip $tmp
    $bin = (Get-ChildItem $tmp -Recurse -Filter fluidsynth.exe | Select-Object -First 1).DirectoryName
    Copy-Item "$bin\*" "$vendor\fluidsynth\bin" -Recurse -Force
    Invoke-WebRequest "https://raw.githubusercontent.com/FluidSynth/fluidsynth/$($rel.tag_name)/LICENSE" `
        -OutFile "$vendor\licenses\fluidsynth-LGPL-2.1.txt"
    "FluidSynth $($rel.tag_name)`nBinary: $($asset.browser_download_url)`nSource: https://github.com/FluidSynth/fluidsynth/tree/$($rel.tag_name)" |
        Out-File "$vendor\licenses\fluidsynth-source.txt" -Encoding utf8
}
Invoke-Checked "$vendor\fluidsynth\bin\fluidsynth.exe" @("--version")

if (-not (Get-ChildItem "$vendor\soundfonts\*.sf2" -ErrorAction SilentlyContinue)) {
    Write-Host "Downloading piano SoundFont: $SoundFontUrl"
    $arc = "$vendor\downloads\piano.7z"
    Invoke-WebRequest $SoundFontUrl -OutFile $arc
    $tmp = "$vendor\downloads\piano"
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    Invoke-Checked $py @("-m", "pip", "install", "py7zr")
    Invoke-Checked $py @("-c", "import py7zr, sys; py7zr.SevenZipFile(sys.argv[1]).extractall(sys.argv[2])", $arc, $tmp)
    $sf2 = Get-ChildItem $tmp -Recurse -Filter *.sf2 | Sort-Object Length -Descending | Select-Object -First 1
    if (-not $sf2) { throw "No .sf2 found in $SoundFontUrl" }
    Copy-Item $sf2.FullName "$vendor\soundfonts\"
    Get-ChildItem $tmp -Recurse -Include *.txt, *.md, README*, LICENSE*, COPYING* |
        ForEach-Object { Copy-Item $_.FullName "$vendor\licenses\soundfont-$($_.Name)" }
    "Upright Piano KW by FreePats, CC0 1.0`nSource: $SoundFontUrl`nhttps://freepats.zenvoid.org/Piano/acoustic-grand-piano.html" |
        Out-File "$vendor\licenses\soundfont-source.txt" -Encoding utf8
}

if (-not (Test-Path "$vendor\licenses\ffmpeg-GPLv3.txt")) {
    Invoke-WebRequest "https://raw.githubusercontent.com/FFmpeg/FFmpeg/master/COPYING.GPLv3" `
        -OutFile "$vendor\licenses\ffmpeg-GPLv3.txt"
}

# Ship Oemer's models inside the app instead of downloading on first run.
Invoke-Checked $py @("-c", "from smv.omr import ensure_oemer_checkpoints; ensure_oemer_checkpoints()")

Invoke-Checked $py @("-m", "PyInstaller", "smv.spec", "--noconfirm", "--clean")

$app = "dist\sheet-music-visualizer"
Copy-Item THIRD_PARTY_LICENSES.txt $app
Copy-Item "$vendor\licenses" "$app\licenses" -Recurse -Force
Invoke-Checked "$app\sheet-music-visualizer.exe" @("--version")

$zip = if ($Edition -eq "gpu") { "dist\sheet-music-visualizer-gpu-win64.zip" } else { "dist\sheet-music-visualizer-win64.zip" }
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $app -DestinationPath $zip
$size = "{0:N0} MB" -f ((Get-Item $zip).Length / 1MB)
Write-Host "Built $app and $zip ($size)"

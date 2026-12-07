# videoforge setup (Windows 10/11): render environment, AI venvs, tool repos, helper binaries and gguf (docs/setup.md).
# Run from the repo root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File setup\install.ps1 [-AiRoot E:\ai] [-Optional] [-DryRun]
# -AiRoot    where venvs, tools and models go (default: $env:VF_AI_ROOT, else C:\videoforge-ai); saved with setx
# -Optional  also the judge venv (acting judge for voice takes)
# -DryRun    only print what would run
# Safe to run again: a venv or repo that already exists is skipped (its packages are re-checked by pip).
# Model weights are not fetched here: they download on first use (or up front with vf.gen.fetch_models, see the end).
param(
    [string]$AiRoot = $(if ($env:VF_AI_ROOT) { $env:VF_AI_ROOT } elseif (Test-Path 'D:\claude_work\hero_film') { 'D:\claude_work\hero_film' } else { 'C:\videoforge-ai' }),
    [switch]$Optional,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest's progress bar slows downloads badly in PowerShell 5.1
$repo = Split-Path -Parent $PSScriptRoot

function Step($what, [scriptblock]$do) {
    Write-Host "-> $what" -ForegroundColor Cyan
    if (-not $DryRun) { & $do; if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "failed: $what (exit $LASTEXITCODE)" } }
}

foreach ($exe in 'py', 'git', 'ffmpeg') {
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
        throw "$exe is not on PATH. Install the prerequisites, open a new terminal, run this again:`n  winget install Python.Python.3.12 Git.Git Gyan.FFmpeg"
    }
}
# through cmd: a missing 3.12 must not raise PowerShell's NativeCommandError before the message below
cmd /c "py -3.12 --version >nul 2>&1"
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 not found. Install it, open a new terminal, run this again:`n  winget install Python.Python.3.12" }
$global:LASTEXITCODE = 0
$drive = Split-Path -Qualifier $AiRoot
$free = (Get-PSDrive ($drive.TrimEnd(':')) -ErrorAction SilentlyContinue).Free
if ($free -and $free -lt 170GB) {
    Write-Host ("warning: {0} has {1:N0} GB free; the AI part needs ~20 GB now and up to ~150 GB of model weights later (-AiRoot picks another drive)." -f $drive, ($free / 1GB)) -ForegroundColor Yellow
}
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Host 'warning: nvidia-smi not found: no NVIDIA driver? The AI stages need one (install the latest NVIDIA driver).' -ForegroundColor Yellow
}

Step "render environment: pip install -e .[gpu] (in $repo)" { py -3.12 -m pip install -e "$repo[gpu]" }
Step "gguf into $repo\.pydeps" { py -3.12 -m pip install --target "$repo\.pydeps" gguf==0.19.0 }

if ($env:VF_AI_ROOT -ne $AiRoot) {
    Step "setx VF_AI_ROOT $AiRoot (new terminals see it)" { setx VF_AI_ROOT "$AiRoot" | Out-Null }
}
$envs = Join-Path $AiRoot 'tools\envs'
$venvs = [ordered]@{ gen = 'cu128'; tts = 'cu124'; talk = 'cu128'; music = 'cu128' }
if ($Optional) { $venvs['judge'] = 'cu126' }
foreach ($k in $venvs.Keys) {
    $dir = Join-Path $envs $k
    if (-not (Test-Path (Join-Path $dir 'Scripts\python.exe'))) {
        Step "venv $k at $dir" { py -3.12 -m venv "$dir" }
    }
    $index = "https://download.pytorch.org/whl/$($venvs[$k])"
    Step "packages for $k (torch $($venvs[$k]); several minutes, a few GB)" {
        & (Join-Path $dir 'Scripts\pip.exe') install -r (Join-Path $repo "setup\requirements-$k.txt") --extra-index-url $index
    }
}

$tools = Join-Path $AiRoot 'tools'
foreach ($r in @(@('wan2gp', 'https://github.com/deepbeepmeep/Wan2GP.git'),
                 @('ACE-Step-1.5', 'https://github.com/ace-step/ACE-Step-1.5.git'))) {
    $dest = Join-Path $tools $r[0]
    if (-not (Test-Path $dest)) { Step "clone $($r[1]) -> $dest" { git clone --depth 1 $r[1] "$dest" } }
}

foreach ($b in @(@('rife', 'rife-ncnn-vulkan-20221029-windows\rife-ncnn-vulkan.exe',
                   'https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip'),
                 @('esrgan', 'realesrgan-ncnn-vulkan.exe',
                   'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip'))) {
    $dest = Join-Path $tools $b[0]
    if (-not (Test-Path (Join-Path $dest $b[1]))) {
        Step "download $($b[0]) -> $dest" {
            $zip = Join-Path $env:TEMP "vf-$($b[0]).zip"
            Invoke-WebRequest -Uri $b[2] -OutFile $zip -UseBasicParsing
            Expand-Archive -Path $zip -DestinationPath $dest -Force
            Remove-Item $zip
        }
    }
}

Write-Host ''
Write-Host 'Done. Model weights download on first use (~150 GB disk in total).' -ForegroundColor Green
Write-Host "To fetch the quality video model now (from the repo folder): cd '$repo'; & '$envs\gen\Scripts\python.exe' -m vf.gen.fetch_models"
Write-Host 'Open a new terminal and run: vf setup'

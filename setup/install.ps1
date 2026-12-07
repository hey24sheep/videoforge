# videoforge setup (Windows 10/11): the AI venvs, tool repos and gguf from README "Setup", steps 2-4.
# Run from the repo root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File setup\install.ps1 [-AiRoot E:\ai] [-Optional] [-DryRun]
# -AiRoot    where venvs, tools and models go (default: $env:VF_AI_ROOT, else D:\claude_work\hero_film); saved with setx
# -Optional  also the judge venv (acting judge for voice takes)
# -DryRun    only print what would run
# Safe to run again: a venv or repo that already exists is skipped (its packages are re-checked by pip).
# Binaries (rife-ncnn-vulkan, realesrgan-ncnn-vulkan) and model weights are not fetched: see the last lines it prints.
param(
    [string]$AiRoot = $(if ($env:VF_AI_ROOT) { $env:VF_AI_ROOT } else { 'D:\claude_work\hero_film' }),
    [switch]$Optional,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

function Step($what, [scriptblock]$do) {
    Write-Host "-> $what" -ForegroundColor Cyan
    if (-not $DryRun) { & $do; if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "failed: $what (exit $LASTEXITCODE)" } }
}

foreach ($exe in 'py', 'git', 'ffmpeg') {
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { throw "$exe is not on PATH (README Setup, step 1)" }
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
    Step "packages for $k (torch $($venvs[$k]))" {
        & (Join-Path $dir 'Scripts\pip.exe') install -r (Join-Path $repo "setup\requirements-$k.txt") --extra-index-url $index
    }
}

$tools = Join-Path $AiRoot 'tools'
foreach ($r in @(@('wan2gp', 'https://github.com/deepbeepmeep/Wan2GP.git'),
                 @('ACE-Step-1.5', 'https://github.com/ace-step/ACE-Step-1.5.git'))) {
    $dest = Join-Path $tools $r[0]
    if (-not (Test-Path $dest)) { Step "clone $($r[1]) -> $dest" { git clone --depth 1 $r[1] "$dest" } }
}

Write-Host ''
Write-Host 'Still by hand (see README Setup step 4-5):' -ForegroundColor Yellow
Write-Host "  rife-ncnn-vulkan    -> $tools\rife    (or set VF_RIFE)"
Write-Host "  realesrgan-ncnn-vulkan -> $tools\esrgan  (or set VF_ESRGAN)"
Write-Host '  model weights download on first use; the quality video model up front:'
Write-Host "  $envs\gen\Scripts\python.exe -m vf.gen.fetch_models"
Write-Host 'Then open a new terminal and run: vf doctor'

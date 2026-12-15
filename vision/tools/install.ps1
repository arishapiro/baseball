# The first-time setup for Start Baseball.bat: micromamba (a single-file installer for Python and its
# libraries) into runtime\, then the environment in environment.yml into runtime\env. Nothing is installed
# outside this folder and no administrator rights are needed; deleting the folder removes it all.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"            # the progress bar makes the download many times slower
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root "runtime"
New-Item -ItemType Directory -Force -Path $runtime | Out-Null
$mm = Join-Path $runtime "micromamba.exe"
if (-not (Test-Path $mm)) {
    Write-Host "Downloading micromamba..."
    Invoke-WebRequest -Uri "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64" -OutFile $mm
}
$env:MAMBA_ROOT_PREFIX = Join-Path $runtime "mamba"
Write-Host "Installing Python and the AI libraries (the longest part)..."
& $mm create -y -p (Join-Path $runtime "env") -f (Join-Path $root "environment.yml")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Set up."

# dev.ps1 - run with: .\dev.ps1 [-Gpu] [-Reload] [-Install] [-Port 8000] [-BindHost 0.0.0.0] [-PythonPath "C:\Python311\python.exe"]
param(
    [switch]$Gpu,
    [switch]$Reload,
    [switch]$Install,
    [int]$Port = 8000,
    [string]$BindHost = "0.0.0.0",
    [string]$PythonPath
)
$ErrorActionPreference = "Stop"
function Resolve-Python {
    param([string]$Preferred)
    $candidates = @()
    if ($Preferred) { $candidates += $Preferred }
    # Try common Windows launchers/interpreters
    $candidates += @(
        "py.exe",           # Python launcher
        "py",               # launcher without .exe
        "python.exe",
        "python3.exe",
        "python",
        "python3"
    )
    foreach ($c in $candidates) {
        try {
            $item = Get-Command $c -ErrorAction Stop
            return $item.Path
        }
        catch { }
    }
    return $null
}
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $root ".venv"
# Find a Python we can use to create the venv
$py = Resolve-Python -Preferred $PythonPath
if (-not $py) {
    throw "No Python interpreter found. Install Python 3.10+ and ensure 'py' or 'python' is on PATH, or pass -PythonPath 'C:\Path\to\python.exe'."
}
# Create venv if missing
if (-not (Test-Path $venv)) {
    Write-Host "Creating virtual environment at '$venv' using '$py' ..."
    & $py -m venv "$venv"
}
# The venv's Python
$venvPy = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    throw "Could not find venv python at '$venvPy'."
}
# Choose requirements file
$req = Join-Path $root ($(if ($Gpu) { "requirements-gpu.txt" } else { "requirements.txt" }))
if (-not (Test-Path $req)) {
    throw "Requirements file not found: $req"
}
# Install dependencies on first run or when -Install
$uvicornExe = Join-Path $venv "Scripts\uvicorn.exe"
if ($Install -or -not (Test-Path $uvicornExe)) {
    Write-Host "Upgrading pip ..."
    & $venvPy -m pip install --upgrade pip
    Write-Host "Installing dependencies from $(Split-Path $req -Leaf) ..."
    & $venvPy -m pip install -r "$req"
}
# Start server
Write-Host "Starting server on http://$BindHost`:$Port ..."
$args = @("app.app:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) { $args += "--reload" }
& $venvPy -m uvicorn @args
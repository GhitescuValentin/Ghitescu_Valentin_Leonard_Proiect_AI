# run_web_windowed.ps1 — starts Streamlit in a new window and writes the PID to a file
# Usage: Double-click or run in PowerShell

# Determine script directory and project root
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$projectRoot = Join-Path $scriptDir "..\.."
if (-not (Test-Path (Join-Path $projectRoot ".venv\Scripts\Activate.ps1"))) {
    $projectRoot = Join-Path $scriptDir ".."
}

# Prefer venv python if available
$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonPath)) {
    Write-Output "Warning: venv python not found at $pythonPath. Falling back to system python."
    $pythonPath = "python"
}

# Ensure previous PID file removed if stale
$pidFile = Join-Path $scriptDir ".streamlit_pid"
if (Test-Path $pidFile) { Remove-Item $pidFile -ErrorAction SilentlyContinue }

# Start Streamlit in a new window and capture PID
$arg = "-m streamlit run `"$scriptDir\app.py`" --server.port 8501"
$proc = Start-Process -FilePath $pythonPath -ArgumentList $arg -PassThru
if ($proc -and $proc.Id) {
    $proc.Id | Out-File -FilePath $pidFile -Encoding ASCII
    Write-Output "Started Streamlit (PID $($proc.Id)). PID written to $pidFile"
    Write-Output "A new window was opened to run Streamlit. Close that window or use stop_web_windowed.ps1 to stop it."
} else {
    Write-Output "Failed to start Streamlit. Check that Streamlit is installed and Python path is correct: $pythonPath"
}

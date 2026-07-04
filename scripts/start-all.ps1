# ============================================================================
# Start ALL services (middleware + backend + frontend) in separate windows
# ============================================================================
# Usage:  .\scripts\start-all.ps1
# Stop:   close each window, or Ctrl+C in each
# ============================================================================

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Open-Terminal($title, $command) {
    Write-Host "Starting: $title" -ForegroundColor Cyan
    Start-Process powershell -ArgumentList @(
        "-NoExit",
        "-Command",
        "Set-Location '$Root'; `$Host.UI.RawUI.WindowTitle = '$title'; $command"
    )
}

# 1. Middleware
Open-Terminal "Copilot - Middleware" ".\scripts\start-middleware.ps1 up"

Write-Host "Waiting 30s for middleware to be healthy..." -ForegroundColor Yellow
Start-Sleep -Seconds 30
.\scripts\start-middleware.ps1 health

# 2. Backend
Open-Terminal "Copilot - Backend" "uv run uvicorn copilot.main:app --reload --host 0.0.0.0 --port 8000"

# 3. Frontend
Open-Terminal "Copilot - Frontend" "cd frontend; npm run dev"

Write-Host ""
Write-Host "All services started. Open: " -ForegroundColor Green -NoNewline
Write-Host "http://localhost:5173" -ForegroundColor Cyan
Write-Host ""
Write-Host "API docs: http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host "MinIO:    http://localhost:9001  (minioadmin / minioadmin)" -ForegroundColor Cyan
Write-Host "RabbitMQ: http://localhost:15672 (copilot / copilot)" -ForegroundColor Cyan
Write-Host ""
Write-Host "Close each window to stop that service." -ForegroundColor Yellow

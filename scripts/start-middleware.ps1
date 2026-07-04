# ============================================================================
# Enterprise Knowledge Copilot — Middleware Helper (PowerShell)
# ----------------------------------------------------------------------------
# Usage:
#   .\scripts\start-middleware.ps1 up       # start all services
#   .\scripts\start-middleware.ps1 down     # stop (keeps volumes)
#   .\scripts\start-middleware.ps1 reset    # stop + remove all data
#   .\scripts\start-middleware.ps1 status   # show running services
#   .\scripts\start-middleware.ps1 health   # check health of each service
#   .\scripts\start-middleware.ps1 logs     # tail logs
# ============================================================================

param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("up", "down", "reset", "status", "logs", "health", "psql", "redis")]
    [string]$Command
)

$ErrorActionPreference = "Stop"
$ComposeFile = "docker-compose.middleware.yml"
$ProjectName = "copilot-middleware"

function Write-Header($msg) {
    Write-Host ""
    Write-Host "=== $msg ===" -ForegroundColor Cyan
    Write-Host ""
}

switch ($Command) {
    "up" {
        Write-Header "Starting middleware stack"
        docker compose -f $ComposeFile -p $ProjectName up -d
        Write-Host ""
        Write-Host "[OK] Middleware started. Run '.\scripts\start-middleware.ps1 status' to verify." -ForegroundColor Green
    }
    "down" {
        Write-Header "Stopping middleware (keeping volumes)"
        docker compose -f $ComposeFile -p $ProjectName down
    }
    "reset" {
        Write-Header "Resetting middleware (REMOVING ALL DATA)"
        $confirm = Read-Host "Type 'yes' to confirm data deletion"
        if ($confirm -eq "yes") {
            docker compose -f $ComposeFile -p $ProjectName down -v
            Write-Host "[OK] All volumes removed." -ForegroundColor Green
        } else {
            Write-Host "Cancelled." -ForegroundColor Yellow
        }
    }
    "status" {
        Write-Header "Service status"
        docker compose -f $ComposeFile -p $ProjectName ps
    }
    "logs" {
        Write-Header "Tailing logs (Ctrl+C to exit)"
        docker compose -f $ComposeFile -p $ProjectName logs -f
    }
    "health" {
        Write-Header "Health checks"

        Write-Host "[1/6] PostgreSQL..." -NoNewline
        docker exec copilot-postgres pg_isready -U copilot 2>$null
        if ($LASTEXITCODE -eq 0) { Write-Host " OK" -ForegroundColor Green } else { Write-Host " FAIL" -ForegroundColor Red }

        Write-Host "[2/6] Redis..." -NoNewline
        $r = docker exec copilot-redis redis-cli ping 2>$null
        if ($r -eq "PONG") { Write-Host " OK" -ForegroundColor Green } else { Write-Host " FAIL" -ForegroundColor Red }

        Write-Host "[3/6] RabbitMQ..." -NoNewline
        docker exec copilot-rabbitmq rabbitmq-diagnostics -q check_running 2>$null
        if ($LASTEXITCODE -eq 0) { Write-Host " OK" -ForegroundColor Green } else { Write-Host " FAIL" -ForegroundColor Red }

        Write-Host "[4/6] MinIO..." -NoNewline
        docker exec copilot-minio mc ready local 2>$null
        if ($LASTEXITCODE -eq 0) { Write-Host " OK" -ForegroundColor Green } else { Write-Host " FAIL" -ForegroundColor Red }

        Write-Host "[5/6] Elasticsearch..." -NoNewline
        try {
            $es = Invoke-RestMethod "http://localhost:9200/_cluster/health" -TimeoutSec 5
            Write-Host " $($es.status)" -ForegroundColor ($(if ($es.status -eq "green" -or $es.status -eq "yellow") { "Green" } else { "Red" }))
        } catch {
            Write-Host " FAIL" -ForegroundColor Red
        }

        Write-Host "[6/6] Milvus..." -NoNewline
        try {
            $null = Invoke-WebRequest "http://localhost:9091/healthz" -TimeoutSec 5 -UseBasicParsing
            Write-Host " OK" -ForegroundColor Green
        } catch {
            Write-Host " FAIL" -ForegroundColor Red
        }
    }
    "psql" {
        docker exec -it copilot-postgres psql -U copilot -d copilot
    }
    "redis" {
        docker exec -it copilot-redis redis-cli
    }
}

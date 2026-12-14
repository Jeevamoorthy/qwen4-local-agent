<#
.SYNOPSIS
  One-click launcher for the Qwen4 Agent Workspace.
  Starts llama-server supervisor + compacting_proxy silently in the background,
  waits for /health, opens qwen4_cli.py in this single window, and cleans up on exit.
#>
param(
    [switch]$LowRamMode,
    [switch]$NoVision,
    [switch]$WithVision,
    [switch]$Rebuild,
    [switch]$KeepWarm
)
if ($WithVision) { $NoVision = $false } else { $NoVision = $true }
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$LogDir = Join-Path $Root "Qwen4_Workspace\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$supOut = Join-Path $LogDir "bg_supervisor.out.log"
$supErr = Join-Path $LogDir "bg_supervisor.err.log"
$prxOut = Join-Path $LogDir "bg_proxy.out.log"
$prxErr = Join-Path $LogDir "bg_proxy.err.log"

$Exe = Join-Path $Root "target\release\qwen4.exe"
$env:QWEN4_ROOT = $Root
$supProc = $null
$prxProc = $null

function Stop-PortOwner {
    param([int]$Port)
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        $conns | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Milliseconds 100
    }
}

function Wait-EndpointReady {
    param([string]$Url, [string]$Label, [int]$TimeoutSec = 180, $Proc = $null, [string]$ErrLog = "")
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if ($Proc -and $Proc.HasExited) {
            $errText = if ($ErrLog -and (Test-Path $ErrLog)) { Get-Content $ErrLog -Raw } else { "" }
            throw "$Label exited early (code $($Proc.ExitCode)).`n$errText"
        }
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { return $true }
        } catch { }
        Start-Sleep -Milliseconds 50
    }
    throw "Timed out waiting for $Label ($Url)"
}

try {
    Write-Host "==========================================" -ForegroundColor Cyan
    Write-Host "  Qwen4-35B-A3B Local Agent (128K + MCP)  " -ForegroundColor Cyan
    Write-Host "==========================================" -ForegroundColor Cyan

    # 1. Start supervisor + llama-server on internal port 8079 with vision + MCP
    $upAlready = $false
    try {
        $h = Invoke-WebRequest -Uri "http://127.0.0.1:8079/health" -UseBasicParsing -TimeoutSec 1
        if ($h.StatusCode -eq 200) {
            $props = Invoke-RestMethod -Uri "http://127.0.0.1:8079/props" -TimeoutSec 2
            if ($NoVision -or ($props.modalities -and $props.modalities.vision -eq $true)) { $upAlready = $true }
        }
    } catch { }

    if (-not $upAlready) {
        Stop-PortOwner -Port 8079
        $existingLlama = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
        if ($existingLlama) {
            $existingLlama | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 150
        }
        Write-Host "[1/3] Starting Qwen4 inference engine (port 8079) in background..." -ForegroundColor Yellow
        $supArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$Root\run_qwen4_supervisor.ps1`" -Port 8079 -SkipHash -SkipPreflightRam -FastBoot"
        if ($LowRamMode) { $supArgs += " -LowRamMode" }
        if ($NoVision) { $supArgs += " -NoVision" } else { $supArgs += " -WithVision" }
        $supProc = Start-Process -FilePath "powershell.exe" -ArgumentList $supArgs -WindowStyle Hidden -RedirectStandardOutput $supOut -RedirectStandardError $supErr -PassThru
        Wait-EndpointReady -Url "http://127.0.0.1:8079/health" -Label "llama-server (8079)" -TimeoutSec 240 -Proc $supProc -ErrLog $supErr | Out-Null
    } else {
        Write-Host "[1/3] Inference engine already running on 127.0.0.1:8079." -ForegroundColor Green
    }

    # 2. Restart proxy on 8080; only rebuild when binary is missing or sources changed
    Stop-PortOwner -Port 8080
    $existingQwen4 = Get-Process -Name "qwen4" -ErrorAction SilentlyContinue
    if ($existingQwen4) {
        $existingQwen4 | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 100
    }
    $needsBuild = $Rebuild -or -not (Test-Path $Exe)
    if (-not $needsBuild) {
        $exeTime = (Get-Item $Exe).LastWriteTimeUtc
        $newerSrc = Get-ChildItem (Join-Path $Root "src"), (Join-Path $Root "Cargo.toml") -File -ErrorAction SilentlyContinue |
            Where-Object { $_.LastWriteTimeUtc -gt $exeTime } | Select-Object -First 1
        if ($newerSrc) { $needsBuild = $true }
    }
    if ($needsBuild) {
        & cargo build --release --manifest-path "$Root\Cargo.toml"
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed (install Rust from https://rustup.rs)" }
    }
    Write-Host "[2/3] Starting unified Llama Chat + Compaction + Plugin UI on 8080..." -ForegroundColor Yellow
    $prxProc = Start-Process -FilePath $Exe -ArgumentList "proxy" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $prxOut -RedirectStandardError $prxErr -PassThru
    Wait-EndpointReady -Url "http://127.0.0.1:8080/api/folder" -Label "unified UI (8080)" -TimeoutSec 30 -Proc $prxProc -ErrLog $prxErr | Out-Null

    # 3. Launch interactive CLI + open http://127.0.0.1:8080 + start X-close watchdog
    if (-not $KeepWarm) {
        $watchCmd = "while (Get-Process -Id $PID -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 2 }; & `"$Root\stop_qwen4.ps1`""
        Start-Process -FilePath "powershell.exe" -ArgumentList "-NoProfile -ExecutionPolicy Bypass -Command $watchCmd" -WindowStyle Hidden | Out-Null
    }
    Write-Host "[3/3] Opening http://127.0.0.1:8080 and Qwen4 Terminal Agent..." -ForegroundColor Green
    Start-Process "http://127.0.0.1:8080"
    Write-Host ""
    & $Exe cli
}
catch {
    Write-Host "`n[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    Read-Host "Press Enter to close"
}
finally {
    Write-Host "`n[Cleanup] Shutting down background services..." -ForegroundColor Yellow
    if ($prxProc -and -not $prxProc.HasExited) {
        Stop-Process -Id $prxProc.Id -Force -ErrorAction SilentlyContinue
    }
    if (-not $KeepWarm) {
        if ($supProc -and -not $supProc.HasExited) {
            Stop-Process -Id $supProc.Id -Force -ErrorAction SilentlyContinue
        }
        Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Write-Host "[Cleanup] Done. RAM and GPU VRAM released." -ForegroundColor Green
    } else {
        Write-Host "[Cleanup] Proxy stopped; llama-server kept warm on 8079 for instant next boot." -ForegroundColor Green
    }
}

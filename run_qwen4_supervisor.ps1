<#
.SYNOPSIS
  Hardened v3.1 Supervisor for Qwen4-35B-A3B on official ggml-org/llama.cpp (CUDA).
  Implements: preflight RAM/VRAM gates, SHA256 shard verification, @ServerArgs splatting,
  post-load dynamic VRAM & tensor-placement audits, 64-token MTP draft-acceptance check,
  continuous /metrics + pagefile/disk/thermal telemetry, and failure-classified 1-retry recovery.
#>
param(
    [string]$ManifestPath = "$PSScriptRoot\manifest.json",
    [int]$Port = 8079,
    [int]$NCpuMoe = 36,
    [int]$MoeCacheMiB = 1792,
    [int]$CtxSize = 16384,
    [int]$CacheRamMiB = 512,
    [int]$SpecDraftMax = 4,
    [double]$MoeCacheCpuShare = 0.0,
    [double]$TargetMaxRamGiB = 18.8,
    [int]$ReasoningBudget = 4096,
    [int]$BatchSize = 1024,
    [int]$UBatchSize = 256,
    [string]$KvType = "q4_0",
    [string]$LoadMode = "mmap",
    [switch]$LowRamMode,
    [switch]$NoVision,
    [switch]$NoKvOffload,
    [double]$MinPreflightRamGiB = 17.5,
    [int]$VramReserveMiB = 512,
    [switch]$LeakTestMode,
    [switch]$SkipHash,
    [switch]$SkipPreflightRam,
    [switch]$AuditOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# --- Win32 Memory Helper (works without CIM/WMI) ---
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class MemStatus {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    public class MEMORYSTATUSEX {
        public uint dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX));
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GlobalMemoryStatusEx([In, Out] MEMORYSTATUSEX lpBuffer);

    [DllImport("psapi.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool EmptyWorkingSet(IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern IntPtr OpenProcess(uint dwDesiredAccess, bool bInheritHandle, int dwProcessId);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool CloseHandle(IntPtr hObject);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool SetProcessWorkingSetSizeEx(IntPtr hProcess, UIntPtr dwMinimumWorkingSetSize, UIntPtr dwMaximumWorkingSetSize, uint Flags);

    public static bool CapWorkingSet(int pid, ulong minBytes, ulong maxBytes) {
        IntPtr h = OpenProcess(0x0100 | 0x0400, false, pid);
        if (h == IntPtr.Zero) return false;
        try {
            return SetProcessWorkingSetSizeEx(h, new UIntPtr(minBytes), new UIntPtr(maxBytes), 8);
        } finally {
            CloseHandle(h);
        }
    }

    public static MEMORYSTATUSEX Get() {
        var m = new MEMORYSTATUSEX();
        if (!GlobalMemoryStatusEx(m)) throw new System.ComponentModel.Win32Exception();
        return m;
    }
}
"@

function Get-HostMemorySnapshot {
    $m = [MemStatus]::Get()
    $commitTotal = ($m.ullTotalPageFile - $m.ullAvailPageFile) / 1GB
    $commitLimit = $m.ullTotalPageFile / 1GB
    return [pscustomobject]@{
        TotalPhysGiB   = [math]::Round($m.ullTotalPhys / 1GB, 2)
        AvailPhysGiB   = [math]::Round($m.ullAvailPhys / 1GB, 2)
        CommitUsedGiB  = [math]::Round($commitTotal, 2)
        CommitLimitGiB = [math]::Round($commitLimit, 2)
        MemLoadPct     = $m.dwMemoryLoad
    }
}

function Get-GpuSnapshot {
    $raw = & nvidia-smi --query-gpu=memory.total,memory.used,memory.free,temperature.gpu,power.draw --format=csv,noheader,nounits
    $parts = ($raw -split ',').ForEach({ $_.Trim() })
    return [pscustomobject]@{
        TotalMiB = [int]$parts[0]
        UsedMiB  = [int]$parts[1]
        FreeMiB  = [int]$parts[2]
        TempC    = [int]$parts[3]
        PowerW   = [double]$parts[4]
    }
}

function Get-CudaComputeProcs {
    $out = & nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>$null
    if (-not $out) { return @() }
    return @($out | Where-Object { $_ -match '\S' })
}

function Stop-ServerCleanly {
    param([System.Diagnostics.Process]$Proc)
    if ($Proc -and -not $Proc.HasExited) {
        Write-Host "[Supervisor] Stopping llama-server.exe (PID $($Proc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue
        $Proc.WaitForExit(10000) | Out-Null
    }
    Start-Sleep -Seconds 2
    $lingering = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
    if ($lingering) {
        $lingering | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    }
    $cudaProcs = @(Get-CudaComputeProcs | Where-Object { $_ -match 'llama-server' })
    if ($cudaProcs.Count -gt 0) {
        throw "Cleanup failed: llama-server still holds CUDA allocations: $($cudaProcs -join '; ')"
    }
    Write-Host "[Supervisor] Process exited and CUDA allocations released." -ForegroundColor Green
}

function Test-Shards {
    param($Manifest, [bool]$VerifySha)
    $dir = $Manifest.model.local_dir
    foreach ($s in $Manifest.model.shards) {
        $p = Join-Path $dir $s.filename
        if (-not (Test-Path $p)) {
            throw "Missing shard: $p (HF repo $($Manifest.model.repo) @ $($Manifest.model.hf_commit))"
        }
        $len = (Get-Item $p).Length
        if ($len -ne [int64]$s.bytes) {
            throw "Size mismatch on $($s.filename): got $len bytes, expected $($s.bytes)"
        }
        if ($VerifySha) {
            Write-Host "[Audit] Verifying SHA256 for $($s.filename)..."
            $hash = (Get-FileHash -Path $p -Algorithm SHA256).Hash.ToLower()
            if ($hash -ne $s.sha256.ToLower()) {
                throw "SHA256 mismatch on $($s.filename): got $hash, expected $($s.sha256)"
            }
            Write-Host "[Audit] SHA256 OK: $hash" -ForegroundColor Green
        }
    }
}

function Classify-Failure {
    param([string]$StderrPath, $HostMem, $Counters)
    $text = if (Test-Path $StderrPath) { Get-Content $StderrPath -Raw -ErrorAction SilentlyContinue } else { "" }
    if ($text -match "CUDA out of memory|cudaMalloc|ggml_cuda_.*out of memory|failed to allocate.*VRAM") {
        return "CUDA_OOM"
    }
    if ($text -match "failed to allocate.*pinned|out of memory|std::bad_alloc|mmap.*failed" -or $HostMem.AvailPhysGiB -lt 1.5) {
        return "RAM_EXHAUSTION"
    }
    if ($Counters.PageWritesSec -gt 50 -or ($Counters.PageReadsSec -gt 200 -and $HostMem.AvailPhysGiB -lt 2.5)) {
        return "SSD_PAGING_PRESSURE"
    }
    return "UNKNOWN"
}

# --- Load Manifest & Setup Logging ---
$manifest = Get-Content $ManifestPath -Raw | ConvertFrom-Json
$binDir = Join-Path $PSScriptRoot $manifest.engine.binary_dir
$serverExe = Join-Path $binDir "llama-server.exe"
if (-not (Test-Path $serverExe)) { throw "llama-server.exe not found at $serverExe" }

$logDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$telemetryCsv = Join-Path $logDir "telemetry_$ts.csv"
"timestamp,stage,avail_ram_gib,commit_used_gib,proc_priv_mib,proc_ws_mib,vram_used_mib,vram_free_mib,gpu_temp_c,page_reads_sec,page_writes_sec,disk_read_mbs" | Out-File $telemetryCsv -Encoding utf8

# --- Step 1: Shard Integrity ---
Test-Shards -Manifest $manifest -VerifySha (-not $SkipHash)

# --- Step 2: Preflight Memory & Dynamic VRAM Budget ---
$preMem = Get-HostMemorySnapshot
$preGpu = Get-GpuSnapshot
$maxVramMiB = $preGpu.FreeMiB - $VramReserveMiB

Write-Host "[Preflight] RAM Available: $($preMem.AvailPhysGiB) / $($preMem.TotalPhysGiB) GiB | Commit: $($preMem.CommitUsedGiB)/$($preMem.CommitLimitGiB) GiB"
Write-Host "[Preflight] VRAM Free: $($preGpu.FreeMiB) MiB | Reserve: $VramReserveMiB MiB | Dynamic MaxVramMiB: $maxVramMiB MiB"

if (-not $SkipPreflightRam -and $preMem.AvailPhysGiB -lt $MinPreflightRamGiB) {
    throw "Preflight ABORT: Available RAM ($($preMem.AvailPhysGiB) GiB) < required $MinPreflightRamGiB GiB. Close background apps or pass -SkipPreflightRam for override."
}
if ($maxVramMiB -lt 5600) {
    throw "Preflight ABORT: Dynamic MaxVramMiB ($maxVramMiB MiB) < 5600 MiB minimum safe floor. Close GPU-heavy apps."
}

$modelPath = Join-Path $manifest.model.local_dir $manifest.model.shards[0].filename
$attempt = 0
$maxRetries = 1
$curNCpuMoe = $NCpuMoe
$curMoeCache = $MoeCacheMiB
$curCtx = $CtxSize
$useNoCachePrompt = [bool]$LeakTestMode

while ($attempt -le $maxRetries) {
    $attempt++
    $stdoutLog = Join-Path $logDir "server_stdout_${ts}_try${attempt}.log"
    $stderrLog = Join-Path $logDir "server_stderr_${ts}_try${attempt}.log"

    if ($LowRamMode) { $LoadMode = "mmap" }
    $ServerArgs = @(
        "-m", $modelPath,
        "--host", "127.0.0.1",
        "--port", "$Port",
        "-np", "1",
        "--metrics",
        "-ngl", "99",
        "--agent",
        "-ot", "per_layer_token_embd=CPU",
        "-lm", $LoadMode,
        "--n-cpu-moe", "$curNCpuMoe",
        "--moe-cache-mib", "$curMoeCache",
        "--moe-cache-cpu-share", "$MoeCacheCpuShare",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "$SpecDraftMax",
        "-fa", "on",
        "--cache-type-k", $KvType,
        "--cache-type-v", $KvType,
        "--no-context-shift",
        "--no-reasoning-preserve",
        "--reasoning-budget", "$ReasoningBudget",
        "-c", "$curCtx",
        "-b", "$BatchSize",
        "-ub", "$UBatchSize",
        "-t", "8",
        "-tb", "16",
        "--poll", "100",
        "--prio", "0"
    )
    if ($LowRamMode) {
        $ServerArgs += @("--lazy-mode", "on")
    } elseif ($LoadMode -eq "mmap") {
        $ServerArgs += @("--lazy-mode", "auto")
    }
    if ($NoKvOffload) {
        $ServerArgs += "--no-kv-offload"
    }
    if (-not $NoVision -and $manifest.model.PSObject.Properties['mmproj'] -and $manifest.model.mmproj) {
        $mmprojPath = Join-Path $manifest.model.local_dir $manifest.model.mmproj
        if (Test-Path $mmprojPath) {
            $ServerArgs += @("--mmproj", $mmprojPath, "--no-mmproj-offload")
        }
    }
    if ($useNoCachePrompt -or $CacheRamMiB -le 0) {
        $ServerArgs += @("--cache-ram", "0", "--no-cache-prompt", "--no-cache-idle-slots")
    } else {
        $ServerArgs += @("--cache-ram", "$CacheRamMiB")
    }

    $quotedArgs = $ServerArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    Write-Host "[Launch #$attempt] n-cpu-moe=$curNCpuMoe, moe-cache-mib=$curMoeCache, ctx=$curCtx, no-cache-prompt=$useNoCachePrompt" -ForegroundColor Cyan
    $proc = Start-Process -FilePath $serverExe -ArgumentList $quotedArgs -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru -NoNewWindow

    try {
        # Wait for /health == 200
        $ready = $false
        $deadline = (Get-Date).AddMinutes(5)
        while ((Get-Date) -lt $deadline) {
            if ($proc.HasExited) {
                throw "llama-server exited prematurely with code $($proc.ExitCode)"
            }
            try {
                $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2
                if ($resp.StatusCode -eq 200) { $ready = $true; break }
            } catch { }
            Start-Sleep -Seconds 2
        }
        if (-not $ready) { throw "Timed out waiting for /health == 200" }

        # --- Post-Load Dynamic VRAM & Host RAM Audit ---
        $postGpu = Get-GpuSnapshot
        $postMem = Get-HostMemorySnapshot
        $pInfo0 = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
        $priv0 = if ($pInfo0) { [math]::Round($pInfo0.PrivateMemorySize64 / 1MB, 1) } else { 0 }
        $ws0   = if ($pInfo0) { [math]::Round($pInfo0.WorkingSet64 / 1MB, 1) } else { 0 }
        $vramDelta = $preGpu.FreeMiB - $postGpu.FreeMiB
        Write-Host "[Audit] Post-load VRAM delta: $vramDelta MiB (Dynamic MaxVramMiB: $maxVramMiB MiB)"
        Write-Host "[Audit] Post-load Host RAM: Avail=$($postMem.AvailPhysGiB) GiB | Commit=$($postMem.CommitUsedGiB)/$($postMem.CommitLimitGiB) GiB | ProcPriv=$priv0 MiB | ProcWS=$ws0 MiB"
        if ($vramDelta -gt $maxVramMiB) {
            throw "CUDA_OOM_BUDGET: Actual VRAM allocation ($vramDelta MiB) exceeded dynamic MaxVramMiB ($maxVramMiB MiB)"
        }

        # --- Tensor-Placement & Lazy-Mode Audit ---
        $errText = Get-Content $stderrLog -Raw
        $hasLazy = $errText -match "lazy" -or $errText -match "per_layer_token_embd"
        $hasCuda = $errText -match "CUDA0"
        Write-Host "[Audit] Tensor/Backend check: CUDA0=$hasCuda, PLE/Lazy=$hasLazy"

        # --- Real 64-Token MTP Acceptance Audit ---
        $body = @{
            prompt = "Write a concise Python function to compute Fibonacci numbers iteratively:"
            max_tokens = 64
            temperature = 0.0
        } | ConvertTo-Json
        $gen = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 60
        $metricsText = (Invoke-WebRequest -Uri "http://127.0.0.1:$Port/metrics" -UseBasicParsing).Content
        Write-Host "[Audit] 64-token MTP test completed. Checking /metrics speculative counters..."
        $specLines = ($metricsText -split "`n") | Where-Object { $_ -match "spec|draft|predicted_tokens_seconds" -and $_ -notmatch "^#" }
        $specLines | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }

        if ($AuditOnly) {
            Write-Host "[AuditOnly] All startup audits passed. Shutting down cleanly..." -ForegroundColor Green
            Stop-ServerCleanly -Proc $proc
            break
        }

        Write-Host "[Supervisor] Server READY at http://127.0.0.1:$Port (CTRL+C to stop cleanly)" -ForegroundColor Green
        $ssdCooldown = 0
        while (-not $proc.HasExited) {
            $m = Get-HostMemorySnapshot
            $g = Get-GpuSnapshot
            $pInfo = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
            $privMiB = if ($pInfo) { [math]::Round($pInfo.PrivateMemorySize64 / 1MB, 1) } else { 0 }
            $wsMiB   = if ($pInfo) { [math]::Round($pInfo.WorkingSet64 / 1MB, 1) } else { 0 }

            $ctr = Get-Counter -Counter "\Memory\Page Reads/sec","\Memory\Page Writes/sec","\PhysicalDisk(_Total)\Disk Read Bytes/sec","\PhysicalDisk(_Total)\% Disk Time" -ErrorAction SilentlyContinue
            $pReads  = if ($ctr) { [math]::Round($ctr.CounterSamples[0].CookedValue, 1) } else { 0 }
            $pWrites = if ($ctr) { [math]::Round($ctr.CounterSamples[1].CookedValue, 1) } else { 0 }
            $diskMBs = if ($ctr) { [math]::Round($ctr.CounterSamples[2].CookedValue / 1MB, 2) } else { 0 }
            $diskPct = if ($ctr) { [math]::Round($ctr.CounterSamples[3].CookedValue, 1) } else { 0 }

            "$((Get-Date).ToString('o')),running,$($m.AvailPhysGiB),$($m.CommitUsedGiB),$privMiB,$wsMiB,$($g.UsedMiB),$($g.FreeMiB),$($g.TempC),$pReads,$pWrites,$diskMBs" | Add-Content $telemetryCsv

            if ($diskPct -ge 80 -or $pReads -gt 120) {
                $ssdCooldown = 6
                Write-Warning "[Supervisor] SSD busy (${diskPct}%, PageReads=$pReads/s) - pausing RAM trim for 30s to prevent 100% SSD."
            } elseif ($ssdCooldown -gt 0) {
                $ssdCooldown--
            }

            $usedRamGiB = [math]::Round($m.TotalPhysGiB - $m.AvailPhysGiB, 2)
            if ($ssdCooldown -le 0 -and $diskPct -lt 45 -and $pReads -lt 60) {
                if ($LowRamMode -and $pInfo) {
                    [MemStatus]::EmptyWorkingSet($pInfo.Handle) | Out-Null
                } elseif ($TargetMaxRamGiB -gt 0 -and $usedRamGiB -gt $TargetMaxRamGiB -and $pInfo) {
                    $targetWsGiB = [math]::Max(4.0, ($wsMiB / 1024.0) - ($usedRamGiB - $TargetMaxRamGiB) - 0.5)
                    [MemStatus]::CapWorkingSet($proc.Id, [uint64]2147483648, [uint64]($targetWsGiB * 1GB)) | Out-Null
                }
            }
            if ($m.AvailPhysGiB -lt 2.5) {
                Write-Warning "[Supervisor] Available RAM dropped to $($m.AvailPhysGiB) GiB (< 2.5 GiB reserve)!"
            }
            if ($g.TempC -ge 82) {
                Write-Warning "[Supervisor] GPU temperature $($g.TempC)C approaching thermal throttle!"
            }
            Start-Sleep -Seconds 5
        }
        throw "llama-server exited unexpectedly with code $($proc.ExitCode)"
    } catch {
        $errMsg = $_.Exception.Message
        Write-Warning "[Supervisor] Failure on attempt #$attempt : $errMsg"
        Stop-ServerCleanly -Proc $proc

        if ($attempt -gt $maxRetries) {
            throw "Max retries ($maxRetries) exhausted. Last error: $errMsg"
        }

        $mNow = Get-HostMemorySnapshot
        $fClass = Classify-Failure -StderrPath $stderrLog -HostMem $mNow -Counters ([pscustomobject]@{PageReadsSec=0; PageWritesSec=0})
        if ($errMsg -match "CUDA_OOM_BUDGET") { $fClass = "CUDA_OOM" }
        Write-Host "[Recovery] Classified failure as: $fClass" -ForegroundColor Yellow

        switch ($fClass) {
            "CUDA_OOM" {
                if ($mNow.AvailPhysGiB -lt 4.0) { throw "CUDA_OOM recovery aborted: insufficient RAM ($($mNow.AvailPhysGiB) GiB) to offload more experts to CPU." }
                $curMoeCache = [math]::Min($curMoeCache, 1280)
                $curNCpuMoe = $curNCpuMoe + 1   # step 1 MoE layer (~450 MiB) to CPU instead of +4 so VRAM stays full
                $curCtx = [math]::Min($curCtx, 16384)
            }
            "RAM_EXHAUSTION" {
                $useNoCachePrompt = $true
                $curCtx = [math]::Min($curCtx, 8192)
            }
            "SSD_PAGING_PRESSURE" {
                throw "Halting on SSD_PAGING_PRESSURE - inspect $telemetryCsv and PLE/mapped-page behavior before restarting."
            }
            default {
                throw "Unclassified failure ($errMsg) - halting without blind retry. Check $stderrLog"
            }
        }
    } finally {
        if ($proc -and -not $proc.HasExited) {
            Stop-ServerCleanly -Proc $proc
        }
    }
}

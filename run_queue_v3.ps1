<#
run_queue_v3.ps1 - runs the v3 pipeline steps one after another.

  1. label WildChat with the Ollama teacher (until 30,000 prompts are labeled in total)
  2. quit Ollama so the GPU is free
  3. Nemotron unsafe labels (CPU/internet)
  4. make train/val/test splits (clean test set)
  5. pretrain v3 (about 18 hours; resumes automatically if it was stopped)
  6. fine-tune v3 on the new splits

Start it from the project folder with the venv active:
    powershell -ExecutionPolicy Bypass -File .\run_queue_v3.ps1

Stop at any time with Ctrl+C. Run the same command again to continue: finished
steps are skipped, labeling and pretraining continue where they stopped.
Everything is also written to logs\queue_v3_<date_time>.txt.

If a step fails, the steps that depend on it are skipped; the others still run
(e.g. a failed Nemotron download does not stop the overnight pretraining).
#>

Set-Location -Path $PSScriptRoot
$ErrorActionPreference = "Continue"
$env:HF_HOME = "C:\hf_cache"
$env:PYTHONUNBUFFERED = "1"          # show progress lines immediately
$env:PYTHONIOENCODING = "utf-8"
$env:OLLAMA_CONTEXT_LENGTH = "4096"  # used if this script has to start Ollama
$env:OLLAMA_NUM_PARALLEL = "4"

$LabelTarget = 30000
$LabelOut    = "data\labeled\teacher_v2_wildchat.jsonl"
$PretrainDir = "artifacts\pretrain_v3"

New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$Log = "logs\queue_v3_$(Get-Date -Format 'yyyyMMdd_HHmm').txt"
$Status = [ordered]@{}

function Say([string]$msg) {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg" | Tee-Object -FilePath $Log -Append | Out-Host
}

function Run-Cmd([string]$cmdline) {
    # cmd /c merges Python's stderr into stdout, so warnings and progress bars show as
    # plain text; Tee-Object prints every line and also writes it to the log.
    Say "> $cmdline"
    cmd /c "$cmdline 2>&1" | Tee-Object -FilePath $Log -Append | Out-Host
    return $LASTEXITCODE
}

function Count-Lines([string]$path) {
    if (-not (Test-Path $path)) { return 0 }
    $n = 0
    foreach ($line in [System.IO.File]::ReadLines((Resolve-Path $path).Path)) { if ($line.Trim()) { $n++ } }
    return $n
}

function Step([string]$name, [string[]]$needs, [scriptblock]$body) {
    foreach ($dep in $needs) {
        if ($Status[$dep] -eq "FAILED" -or $Status[$dep] -eq "SKIPPED (dependency failed)") {
            Say "=== SKIP $name : it needs '$dep', which did not succeed ==="
            $Status[$name] = "SKIPPED (dependency failed)"
            return
        }
    }
    Say "=== START $name ==="
    $t0 = Get-Date
    $result = & $body | Select-Object -Last 1     # only the step's return value counts
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if ("done-before" -eq "$result") {
        $Status[$name] = "already done"
        Say "=== $name was already done, skipped ==="
    } elseif ("$result" -eq "0") {
        $Status[$name] = "OK ($mins min)"
        Say "=== DONE $name ($mins min) ==="
    } else {
        $Status[$name] = "FAILED"
        Say "=== FAILED $name (exit code $result, after $mins min) ==="
    }
}

function Ollama-Up {
    try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "http://localhost:11434/api/tags" | Out-Null; return $true }
    catch { return $false }
}

# ---------------------------------------------------------------- safety checks (before anything runs)
Say "queue started; log file: $Log"
if (Test-Path "$PretrainDir\log.jsonl") {
    # the 300-step trial evaluated at step 100; the real run evaluates every 5,000 steps
    $smoke = Select-String -Path "$PretrainDir\log.jsonl" -Pattern '"step": 100, "eval"' -SimpleMatch -Quiet
    if ($smoke) {
        Say "STOP: $PretrainDir still holds the 300-step trial run. Rename it first:"
        Say "    Rename-Item $PretrainDir pretrain_v3_smoke"
        exit 1
    }
}

# ---------------------------------------------------------------- 1. labeling (GPU, Ollama)
Step "1 label WildChat" @() {
    $have = Count-Lines $LabelOut
    $left = $LabelTarget - $have
    Say "already labeled: $have of $LabelTarget"
    if ($left -le 0) { return "done-before" }
    if (-not (Ollama-Up)) {
        Say "Ollama is not running; starting it ..."
        $app = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
        if (Test-Path $app) { Start-Process $app } else { Start-Process "ollama" -ArgumentList "serve" -WindowStyle Minimized }
        for ($i = 0; $i -lt 30 -and -not (Ollama-Up); $i++) { Start-Sleep 2 }
        if (-not (Ollama-Up)) { Say "Ollama did not start"; return 1 }
    }
    return (Run-Cmd "python scripts\teacher_label_v2.py --in data\prompts\wildchat.jsonl --out $LabelOut --clean-first --limit $left")
}

# ---------------------------------------------------------------- 2. free the GPU
Step "2 quit Ollama" @() {
    Get-Process -Name "ollama app", "ollama", "ollama_llama_server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep 2
        $used = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($used -and [int]$used -lt 1500) { break }
    }
    Say "GPU memory in use now: $used MiB"
    return 0
}

# ---------------------------------------------------------------- 3. Nemotron unsafe labels (CPU)
Step "3 Nemotron labels" @() {
    if (Test-Path "data\labeled\weak_nemotron.jsonl") { return "done-before" }
    return (Run-Cmd "python scripts\build_nemotron_labels.py")
}

# ---------------------------------------------------------------- 4. splits
Step "4 make splits" @("1 label WildChat") {
    return (Run-Cmd "python scripts\make_splits_v2.py")
}

# ---------------------------------------------------------------- 5. pretrain v3 (GPU, ~18 h)
Step "5 pretrain v3" @("2 quit Ollama") {
    $cmd = "python scripts\pretrain_v3.py --config configs\pretrain_v3_bs16.yaml"
    if (Test-Path "$PretrainDir\last.pt") { $cmd += " --resume" }
    return (Run-Cmd $cmd)
}

# ---------------------------------------------------------------- 6. fine-tune v3 (GPU)
Step "6 fine-tune v3" @("4 make splits", "5 pretrain v3") {
    return (Run-Cmd "python scripts\finetune_v3.py --config configs\finetune_v3_bs16.yaml")
}

# ---------------------------------------------------------------- summary
Say "=== SUMMARY ==="
foreach ($k in $Status.Keys) { Say ("  {0,-20} {1}" -f $k, $Status[$k]) }
Say "log file: $Log"

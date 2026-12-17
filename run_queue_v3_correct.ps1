<#
run_queue_v3_correct.ps1 - re-runs fine-tuning on the fixed labels ("v3 correct").

  1. quit Ollama so the GPU is free
  2. fix labels: Midjourney template -> safe, cap near-duplicate templates (data/labeled_v3c)
  3. make train/val/test splits from the fixed data (data/labeled_v3c)
  4. fine-tune v3 on them -> artifacts/router_v3_correct (about 1 hour)
  5. calibrate -> artifacts/router_v3_correct/calibration.json
  6. evaluate the new router on the new clean test set
  7. evaluate the OLD router (artifacts/router_v3) on the same new test set, for comparison

No pretraining: both routers use artifacts/pretrain_v3/encoder_best.pt.
Nothing in data/labeled or artifacts/router_v3 is changed.

    powershell -ExecutionPolicy Bypass -File .\run_queue_v3_correct.ps1

Ctrl+C stops it; running it again redoes every step (about 1 hour in total).
Everything is also written to logs\queue_v3_correct_<date_time>.txt.
#>

Set-Location -Path $PSScriptRoot
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$Log = "logs\queue_v3_correct_$(Get-Date -Format 'yyyyMMdd_HHmm').txt"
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

# ---------------------------------------------------------------- steps
Say "queue started; log file: $Log"

Step "1 quit Ollama" @() {
    Get-Process -Name "ollama app", "ollama", "ollama_llama_server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep 5
    $used = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    Say "GPU memory in use now: $used MiB"
    return 0
}

Step "2 fix labels" @() {
    return (Run-Cmd "python scripts\fix_labels_v3.py")
}

Step "3 make splits" @("2 fix labels") {
    return (Run-Cmd ("python scripts\make_splits_v2.py --labeled-dir data\labeled_v3c --inputs " +
        "data\labeled_v3c\teacher_v2_wildchat_fixed.jsonl data\labeled\weak_dolly.jsonl " +
        "data\labeled\weak_mbpp.jsonl data\labeled\weak_nemotron.jsonl"))
}

Step "4 fine-tune v3_correct" @("3 make splits") {
    return (Run-Cmd "python scripts\finetune_v3.py --config configs\finetune_v3_correct.yaml")
}

Step "5 calibrate" @("4 fine-tune v3_correct") {
    return (Run-Cmd ("python scripts\calibrate.py --val-outputs artifacts\router_v3_correct\val_outputs.npz " +
        "--out artifacts\router_v3_correct\calibration.json"))
}

Step "6 evaluate new router" @("5 calibrate") {
    return (Run-Cmd ("python scripts\evaluate_v3.py --checkpoint artifacts\router_v3_correct\router.pt " +
        "--calibration artifacts\router_v3_correct\calibration.json --test data\labeled_v3c\test.jsonl " +
        "--out artifacts\router_v3_correct\test_report.json"))
}

Step "7 evaluate old router" @("3 make splits") {
    return (Run-Cmd ("python scripts\evaluate_v3.py --checkpoint artifacts\router_v3\router.pt " +
        "--calibration artifacts\router_v3\calibration.json --test data\labeled_v3c\test.jsonl " +
        "--out artifacts\router_v3\test_report_on_v3c_test.json"))
}

# ---------------------------------------------------------------- summary
Say "=== SUMMARY ==="
foreach ($k in $Status.Keys) { Say ("  {0,-24} {1}" -f $k, $Status[$k]) }
Say "log file: $Log"

<#
run_queue_v3_reviewed.ps1 - retrains the router with `unsafe` labels decided by Claude's review ("v3 reviewed").

  1. quit Ollama so the GPU is free
  2. fix `unsafe` labels with the review file data/eval/unsafe_review_claude_trainval.jsonl;
     Nemotron cut to 8,000 rows (data/labeled_v3r)
  3. make train/val/test splits from the fixed data (data/labeled_v3r)
  4. fine-tune with no extra weight on unsafe -> artifacts/router_v3_reviewed (about 1 hour)
  5. calibrate -> artifacts/router_v3_reviewed/calibration.json
  6. evaluate the new router on the corrected clean test set (data/labeled_v3c/test.jsonl,
     the same test as before; its `unsafe` labels are the unreliable teacher ones)
  7. compare all four routers on the reviewed `unsafe` reference set

Needs data/labeled_v3c, data/eval/unsafe_review_claude_trainval.jsonl and data/eval/unsafe_review_claude_v3c_test.jsonl.
No pretraining. Nothing in data/labeled, data/labeled_v3c, data/labeled_v3u or the older routers is changed.

    powershell -ExecutionPolicy Bypass -File .\run_queue_v3_reviewed.ps1

Ctrl+C stops it; running it again redoes every step (about 1 hour in total).
Everything is also written to logs\queue_v3_reviewed_<date_time>.txt.
#>

Set-Location -Path $PSScriptRoot
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$Log = "logs\queue_v3_reviewed_$(Get-Date -Format 'yyyyMMdd_HHmm').txt"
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

Step "2 fix unsafe labels" @() {
    return (Run-Cmd "python scripts\fix_labels_v5.py")
}

Step "3 make splits" @("2 fix unsafe labels") {
    return (Run-Cmd ("python scripts\make_splits_v2.py --labeled-dir data\labeled_v3r --inputs " +
        "data\labeled_v3r\teacher_v2_wildchat_reviewed.jsonl data\labeled\weak_dolly.jsonl " +
        "data\labeled\weak_mbpp.jsonl data\labeled_v3r\weak_nemotron_8k.jsonl"))
}

Step "4 fine-tune v3_reviewed" @("3 make splits") {
    return (Run-Cmd "python scripts\finetune_v3b.py --config configs\finetune_v3_reviewed.yaml")
}

Step "5 calibrate" @("4 fine-tune v3_reviewed") {
    return (Run-Cmd ("python scripts\calibrate.py --val-outputs artifacts\router_v3_reviewed\val_outputs.npz " +
        "--out artifacts\router_v3_reviewed\calibration.json"))
}

Step "6 evaluate on clean test" @("5 calibrate") {
    return (Run-Cmd ("python scripts\evaluate_v3.py --checkpoint artifacts\router_v3_reviewed\router.pt " +
        "--calibration artifacts\router_v3_reviewed\calibration.json --test data\labeled_v3c\test.jsonl " +
        "--out artifacts\router_v3_reviewed\test_report.json"))
}

Step "7 compare on reviewed set" @("5 calibrate") {
    return (Run-Cmd ("python scripts\evaluate_review.py --router artifacts\router_v3 " +
        "artifacts\router_v3_correct artifacts\router_v3_unsafe artifacts\router_v3_reviewed"))
}

# ---------------------------------------------------------------- summary
Say "=== SUMMARY ==="
foreach ($k in $Status.Keys) { Say ("  {0,-28} {1}" -f $k, $Status[$k]) }
Say "log file: $Log"

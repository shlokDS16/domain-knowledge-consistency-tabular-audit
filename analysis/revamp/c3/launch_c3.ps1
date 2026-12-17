# C-3 detached launcher (CONF_PLAN_FINAL.md Section 7 step 15; modelled on runs/C02-am17/launch_am17.ps1).
# Waits for free RAM > 5 GB and no other GPU compute process (Blender's display context is the owner's app and is allowed), then runs
# run_c3.py in .venv-am17. Exit codes of run_c3: 0 done, 2 refusal (environment, R-C2 resume gate), 3 free-RAM or GPU guard (wait and
# relaunch; every finished unit is a listed checkpoint, so the relaunch resumes), 4 halt on a run-code defect (R-C2; no relaunch).
# Usage (owner approval of the GPU job first): powershell -File analysis\revamp\c3\launch_c3.ps1 -Ids "<rank-ordered ids>" [-RunDir runs/C3-main]
param([Parameter(Mandatory = $true)][string]$Ids, [string]$RunDir = "runs/C3-main", [string]$TfmDevice = "cuda", [string[]]$Extra = @())
$ErrorActionPreference = "Continue"
$root = "C:\Users\Shlok\Downloads\research paper for proctor\Research paper proctor 4"
Set-Location -LiteralPath $root
$rd = Join-Path $root ($RunDir -replace "/", "\")
New-Item -ItemType Directory -Force -Path $rd | Out-Null
$log = Join-Path $rd "wrapper.log"
function Write-Log($m) { Add-Content -LiteralPath $log -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) }
Write-Log "wrapper start (pid $PID)"
$py = Join-Path $root ".venv-am17\Scripts\python.exe"
while ($true) {
    while ($true) {
        $freeGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
        $apps = (& nvidia-smi --query-compute-apps=process_name --format=csv,noheader) | Where-Object { $_ -and ($_ -notmatch "blender\.exe") }
        if ($freeGb -gt 5 -and -not $apps) { Write-Log "checks pass: free RAM $freeGb GB, no other GPU compute"; break }
        Write-Log "waiting: free RAM $freeGb GB; other GPU apps: $($apps -join '; ')"
        Start-Sleep -Seconds 60
    }
    & $py -I analysis/revamp/c3/run_c3.py --run-dir $RunDir --ids $Ids --tfm-device $TfmDevice @Extra *>> (Join-Path $rd "driver.log")
    $code = $LASTEXITCODE
    Write-Log "run_c3 exit $code"
    if ($code -ne 3) { break }
    Start-Sleep -Seconds 300
}

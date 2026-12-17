# AM-17 detached launcher (PRP4-S35, OI-041). Waits for free RAM > 5 GB and no other GPU compute process (Blender's display
# context is the owner's app and is allowed), then runs the resumable driver (one unit per fresh process) in .venv-am17.
$ErrorActionPreference = "Continue"
$root = "C:\Users\Shlok\Downloads\research paper for proctor\Research paper proctor 4"
Set-Location -LiteralPath $root
$log = Join-Path $root "runs\C02-am17\launcher.log"
function Write-Log($m) { Add-Content -LiteralPath $log -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) }
Write-Log "launcher start (pid $PID)"
while ($true) {
    $freeGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
    $apps = (& nvidia-smi --query-compute-apps=process_name --format=csv,noheader) | Where-Object { $_ -and ($_ -notmatch "blender\.exe") }
    if ($freeGb -gt 5 -and -not $apps) { Write-Log "checks pass: free RAM $freeGb GB, no other GPU compute"; break }
    Write-Log "waiting: free RAM $freeGb GB; other GPU apps: $($apps -join '; ')"
    Start-Sleep -Seconds 60
}
$py = Join-Path $root ".venv-am17\Scripts\python.exe"
& $py analysis/revamp/main/run_main.py --out runs/C02-am17 --after-freeze --device cuda --tfm-device cuda --drive --tables 196,982,46929,46950 --items a13 *>> (Join-Path $root "runs\C02-am17\driver.log")
Write-Log "driver exit $LASTEXITCODE"

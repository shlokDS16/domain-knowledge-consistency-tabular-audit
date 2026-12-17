#!/usr/bin/env bash
# PRP4-S20, 2026-11-24: rerun e7_sim on CUDA after AM-09 (GATE AM09 PASS). Waits for a gap in the IJDE R1 queue (raingru_ijde.lock absent,
# GPU idle), FR-SB lock not held by a job, free RAM >= 5 GB and freeze verify OK; takes prp4.lock for this one job; releases it on any exit.
set -u
cd "/c/Users/Shlok/Downloads/research paper for proctor/Research paper proctor 4" || exit 1
LOCKD="/c/Users/Shlok/.claude/gpu-locks"; MYLOCK="$LOCKD/prp4.lock"; FRLOCK="/c/Users/Shlok/Downloads/DR Frontiers papers/shared/GPU_LOCK.md"
PY="C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe"
trap 'rm -f "$MYLOCK"' EXIT
free_gb() { powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  frh=$(grep -m1 '^holder:' "$FRLOCK" 2>/dev/null | sed 's/holder: *//' | tr -d '\r')
  fr=$(free_gb | tr -d '\r')
  if [ ! -f "$LOCKD/raingru_ijde.lock" ] && [ "$used" -lt 1500 ] && { [ -z "$frh" ] || [ "$frh" = "none" ]; } && [ "$fr" -ge 5 ]; then
    echo "PRP4 e7_sim (one job, under 1 h) pid $$ since $(date '+%F %T') IST; released when done (contact PRP4-S20)" > "$MYLOCK"
    sleep 5
    [ ! -f "$LOCKD/raingru_ijde.lock" ] && break
    rm -f "$MYLOCK"
  fi
  sleep 20
done
echo "$(date '+%F %T') took prp4.lock (gpu used ${used} MiB, free RAM ${fr} GB)"
python -I tools/freeze_c02.py --verify | tail -1 | grep -q " 0 mismatch" || { echo "FREEZE VERIFY FAILED; lock released"; exit 2; }
L="runs/C02-main/logs/e7_sim_$(date +%Y%m%d-%H%M)"
"$PY" analysis/revamp/main/run_main.py --after-freeze --sim --device cuda > "$L.out" 2> "$L.err"; rc=$?
echo "$(date '+%F %T') e7_sim rc=$rc; $(tail -1 "$L.out"); lock released"
exit $rc

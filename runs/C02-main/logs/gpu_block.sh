#!/usr/bin/env bash
# PRP4-S12, 2026-11-23 (owner: "when it's your turn finish all the GPU tasks in one go, then give the other session access").
# Waits for the RainGRU lock to clear and the GPU to be idle, takes prp4.lock ONCE, runs every remaining PRP4 GPU job back to back
# (freeze verify + free RAM >= 5 GB before each), then releases the lock. The lock is released on any exit, so RainGRU is never blocked
# by a dead PRP4 chain.
cd "/c/Users/Shlok/Downloads/research paper for proctor/Research paper proctor 4" || exit 9
PY="C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe"
LOCKD="/c/Users/Shlok/.claude/gpu-locks"; MYLOCK="$LOCKD/prp4.lock"
ITEMS="${*:-e5_tfm e1b_joint e1_grid41 a2_nest a15_refseed}"
trap 'rm -f "$MYLOCK"' EXIT
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ ! -f "$LOCKD/raingru_ijde.lock" ] && [ "$used" -lt 500 ]; then
    echo "PRP4 block ($ITEMS e7_sim, about 5-6 GPU-h) pid $$ since $(date '+%F %T') IST; released when done (contact PRP4-S12/S20)" > "$MYLOCK"
    sleep 3
    [ ! -f "$LOCKD/raingru_ijde.lock" ] && break
    rm -f "$MYLOCK"
  fi
  sleep 20
done
echo "$(date '+%F %T') PRP4 block took the GPU lock"
run_one() {   # $1 = label, rest = run_main.py args
  label=$1; shift
  python -I tools/freeze_c02.py --verify 2>&1 | tail -1 | grep -q " 0 mismatch" || { echo "BLOCK STOP: freeze verify failed before $label"; exit 2; }
  for w in $(seq 1 60); do
    free=$(powershell -c "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d '\r')
    awk -v f="$free" 'BEGIN{exit !(f >= 5.0)}' && break; sleep 60
  done
  ts=$(date +%Y%m%d-%H%M); L="runs/C02-main/logs/${label}_${ts}"
  echo "$(date '+%F %T') launch $label log $L (free ${free} GB)"
  "$PY" analysis/revamp/main/run_main.py --after-freeze --device cuda --tfm-device cuda "$@" > "$L.out" 2> "$L.err"
  rc=$?
  last=$(grep -E "^(complete|errors|blocked|unported|free_ram|sim done)" "$L.out" | tail -1)
  echo "$(date '+%F %T') end $label rc=$rc :: $last :: done=$(grep -c '^done' "$L.out") memcap=$(grep -c 'MEMCAP' "$L.out") error=$(grep -c '^ERROR' "$L.out")"
  echo "$last" | grep -qE "^(complete|sim done)" || { echo "BLOCK STOP after $label (lock released)"; exit 3; }
}
for item in $ITEMS; do run_one "$item" --items "$item" --drive; done
run_one e7_sim --sim
echo "$(date '+%F %T') PRP4 GPU BLOCK COMPLETE; lock released"

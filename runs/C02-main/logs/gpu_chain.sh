#!/usr/bin/env bash
# PRP4-S12, 2026-11-21: sequential GPU queue of the owner-approved P4 jobs (OI-034), one driver at a time.
# Before each launch: freeze verify (0 mismatch), GPU idle, free RAM >= 5 GB. Stops at the first item whose driver
# does not end with "complete" (errors or blocked), so the controller inspects before anything else runs.
cd "/c/Users/Shlok/Downloads/research paper for proctor/Research paper proctor 4" || exit 9
PY="C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe"
ITEMS="${*:-fact_labels_tfm a13 e6_ne e5_tfm e1b_joint e1_grid41 a2_nest a15_refseed}"   # args override (resume after the 2026-11-22 03:01 Windows Update restart)
for item in $ITEMS; do
  [ -f runs/C02-main/logs/GPU_YIELD ] && { echo "$(date '+%F %T') CHAIN YIELD: GPU_YIELD flag present, $item and later not started"; exit 5; }   # 2026-11-22: GPU sharing with RainGRU
  python -I tools/freeze_c02.py --verify 2>&1 | tail -1 | grep -q " 0 mismatch" || { echo "CHAIN STOP: freeze verify failed before $item"; exit 2; }
  # GPU sharing handshake with the RainGRU IJDE queue (2026-11-22, owner: "cooperate"): never start while its lock exists or the GPU is
  # busy; take prp4.lock for ONE job, then re-check their lock (race guard), release prp4.lock after the job so the queues alternate.
  LOCKD="/c/Users/Shlok/.claude/gpu-locks"; MYLOCK="$LOCKD/prp4.lock"
  while true; do
    [ -f runs/C02-main/logs/GPU_YIELD ] && { echo "$(date '+%F %T') CHAIN YIELD while waiting before $item"; exit 5; }
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    free=$(powershell -c "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d '\r')
    if [ ! -f "$LOCKD/raingru_ijde.lock" ] && awk -v u="$used" -v f="$free" 'BEGIN{exit !(u < 500 && f >= 5.0)}'; then
      echo "PRP4 $item pid $$ since $(date '+%F %T') IST (C02 revamp, contact PRP4-S12)" > "$MYLOCK"
      sleep 3
      [ ! -f "$LOCKD/raingru_ijde.lock" ] && break
      rm -f "$MYLOCK"
    fi
    sleep 60
  done
  ts=$(date +%Y%m%d-%H%M); L="runs/C02-main/logs/${item}_${ts}"
  echo "$(date '+%F %T') launch $item log $L (gpu used ${used} MiB, free ${free} GB)"
  "$PY" analysis/revamp/main/run_main.py --after-freeze --device cuda --tfm-device cuda --items "$item" --drive > "$L.out" 2> "$L.err"
  rc=$?
  rm -f "$MYLOCK"
  sleep 180   # give the RainGRU queue its turn (it polls about every minute) before PRP4 asks again
  last=$(grep -E "^(complete|errors|blocked|unported|free_ram)" "$L.out" | tail -1)
  echo "$(date '+%F %T') end $item rc=$rc :: $last :: done=$(grep -c '^done' "$L.out") memcap=$(grep -c 'MEMCAP' "$L.out") error=$(grep -c '^ERROR' "$L.out")"
  echo "$last" | grep -q "^complete" || { echo "CHAIN STOP after $item"; exit 3; }
done
echo "$(date '+%F %T') CHAIN COMPLETE"

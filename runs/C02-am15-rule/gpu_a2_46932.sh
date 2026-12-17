#!/usr/bin/env bash
# AM-15 part B: resume A2 for table 46932 after free-RAM stops (C02_POST_FREEZE_RECORD.md operational note 2).
cd "/c/Users/Shlok/Downloads/research paper for proctor/Research paper proctor 4"
P=/c/Users/Shlok/envs/prp4-p07/Scripts/python.exe; S=research/revamp/design/am15_staging; L=runs/C02-am15-rule/logs/chain.log
LOCK="/c/Users/Shlok/Downloads/DR Frontiers papers/shared/GPU_LOCK.md"
log(){ echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$L"; }
export C02_USS_CAP_GB=4.0 C02_FREE_MIN_GB=1.0
fr(){ powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1048576*10)" | tr -d '\r'; }
for attempt in 1 2 3; do
  log "46932 A2 attempt $attempt: waiting for free RAM >= 4.5 GB and a free GPU lock"
  n=0; while :; do
    holder=$(grep -m1 '^holder:' "$LOCK" | sed 's/holder: *//'); mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r'); f=$(fr)
    [ "$holder" = "none" ] && [ "${mem:-99999}" -le 2000 ] && [ "${f:-0}" -ge 45 ] && break
    n=$((n+1)); [ $n -ge 360 ] && { log "46932 A2: no launch window in 6 h (free=${f}/10 GB, holder=$holder)"; exit 4; }; sleep 60
  done
  sed -i "s/^holder:.*/holder: PRP4-S31 AM-15 part B A2 table 46932 (runs\/C02-am15-rule), since $(date '+%Y-%m-%d %H:%M') IST/" "$LOCK"
  echo "PRP4-S31 AM-15 A2 46932 since $(date '+%Y-%m-%d %H:%M')" > ~/.claude/gpu-locks/PRP4-S31.lock
  log "46932 A2 attempt $attempt start (free=${f}/10 GB)"
  $P $S/run_am15_rule.py --arms A2 --device cuda --tables 46932 >> runs/C02-am15-rule/logs/tfm_a2_r3.log 2>&1; rc=$?
  sed -i "s/^holder:.*/holder: none/; s/^last:.*/last: PRP4-S31 AM-15 A2 46932 attempt $attempt rc=$rc released $(date '+%Y-%m-%d %H:%M') IST/" "$LOCK"
  rm -f ~/.claude/gpu-locks/PRP4-S31.lock
  log "46932 A2 attempt $attempt rc=$rc; lock released"
  [ $rc -eq 0 ] && exit 0
  tail -3 runs/C02-am15-rule/logs/tfm_a2_r3.log | grep -q "MemGuard: .*free=" || exit $rc
done
exit $rc

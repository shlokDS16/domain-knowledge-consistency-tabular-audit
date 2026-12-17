#!/usr/bin/env bash
# AM-15 part B A2 cuda pass, re-launch with the frozen GPU memory class (C02_POST_FREEZE_RECORD.md "operational note 1").
cd "/c/Users/Shlok/Downloads/research paper for proctor/Research paper proctor 4"
P=/c/Users/Shlok/envs/prp4-p07/Scripts/python.exe; S=research/revamp/design/am15_staging; L=runs/C02-am15-rule/logs/chain.log
LOCK="/c/Users/Shlok/Downloads/DR Frontiers papers/shared/GPU_LOCK.md"
log(){ echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$L"; }
export C02_USS_CAP_GB=4.0 C02_FREE_MIN_GB=1.0
holder=$(grep -m1 '^holder:' "$LOCK" | sed 's/holder: *//')
mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r')
freegb=$(powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1048576*10)" | tr -d '\r')
if [ "$holder" != "none" ] || [ "${mem:-99999}" -gt 2000 ] || [ "${freegb:-0}" -lt 45 ]; then log "A2 relaunch refused (holder=$holder mem=$mem MiB free=${freegb}/10 GB)"; exit 3; fi
sed -i "s/^holder:.*/holder: PRP4-S31 AM-15 part B TabPFN A2 pass (runs\/C02-am15-rule), since $(date '+%Y-%m-%d %H:%M') IST/" "$LOCK"
echo "PRP4-S31 AM-15 A2 cuda since $(date '+%Y-%m-%d %H:%M')" > ~/.claude/gpu-locks/PRP4-S31.lock
log "A2 relaunch (cap 4.0 GB, floor 1.0 GB, free=${freegb}/10 GB, mem=$mem MiB): GPU lock taken"
$P $S/run_am15_rule.py --arms A2 --device cuda >> runs/C02-am15-rule/logs/tfm_a2_r2.log 2>&1; rc=$?
log "A2 pass rc=$rc; one resume attempt if rc!=0"
if [ $rc -ne 0 ]; then $P $S/run_am15_rule.py --arms A2 --device cuda >> runs/C02-am15-rule/logs/tfm_a2_r2.log 2>&1; rc=$?; log "A2 resume rc=$rc"; fi
sed -i "s/^holder:.*/holder: none/; s/^last:.*/last: PRP4-S31 AM-15 part B TabPFN A2 pass rc=$rc released $(date '+%Y-%m-%d %H:%M') IST/" "$LOCK"
rm -f ~/.claude/gpu-locks/PRP4-S31.lock
log "GPU lock released; A2 relaunch end rc=$rc"
exit $rc

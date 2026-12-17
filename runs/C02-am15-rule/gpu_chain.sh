#!/usr/bin/env bash
# AM-15 part B chain (PRP4-S31): wait for CPU tree passes, resume any crashed tree unit, then the TabPFN A2 pass on cuda under the GPU lock.
cd "/c/Users/Shlok/Downloads/research paper for proctor/Research paper proctor 4"
P=/c/Users/Shlok/envs/prp4-p07/Scripts/python.exe; S=research/revamp/design/am15_staging; L=runs/C02-am15-rule/logs/chain.log
LOCK="/c/Users/Shlok/Downloads/DR Frontiers papers/shared/GPU_LOCK.md"
log(){ echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$L"; }
ntree(){ powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*run_am15_rule.py*A4,A6,A17*' }).Count" | tr -d '\r'; }
log "chain start; waiting for tree passes"
while [ "$(ntree)" != "0" ] && [ -n "$(ntree)" ]; do sleep 120; done
log "tree passes ended; resume pass for all tables (skips complete units)"
$P $S/run_am15_rule.py --arms A4,A6,A17 --device cpu >> runs/C02-am15-rule/logs/trees_resume.log 2>&1; log "tree resume rc=$?"
holder=$(grep -m1 '^holder:' "$LOCK" | sed 's/holder: *//')
mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r')
if [ "$holder" != "none" ] || [ "${mem:-99999}" -gt 2000 ]; then log "GPU busy (holder=$holder mem=$mem MiB): not starting"; exit 3; fi
sed -i "s/^holder:.*/holder: PRP4-S31 AM-15 part B TabPFN A2 pass (runs\/C02-am15-rule), since $(date '+%Y-%m-%d %H:%M') IST/" "$LOCK"
echo "PRP4-S31 AM-15 A2 cuda since $(date '+%Y-%m-%d %H:%M')" > ~/.claude/gpu-locks/PRP4-S31.lock
log "GPU lock taken (mem=$mem MiB); A2 cuda pass start"
$P $S/run_am15_rule.py --arms A2 --device cuda >> runs/C02-am15-rule/logs/tfm_a2.log 2>&1; rc=$?
log "A2 pass rc=$rc; one resume attempt if rc!=0"
if [ $rc -ne 0 ]; then $P $S/run_am15_rule.py --arms A2 --device cuda >> runs/C02-am15-rule/logs/tfm_a2.log 2>&1; rc=$?; log "A2 resume rc=$rc"; fi
sed -i "s/^holder:.*/holder: none/; s/^last:.*/last: PRP4-S31 AM-15 part B TabPFN A2 pass rc=$rc released $(date '+%Y-%m-%d %H:%M') IST/" "$LOCK"
rm -f ~/.claude/gpu-locks/PRP4-S31.lock
log "GPU lock released; chain end rc=$rc"
exit $rc

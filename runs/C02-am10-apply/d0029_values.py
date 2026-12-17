"""D0029 per-path values (PRP4-S25, 2026-12-03): for each path in am11_analyze_changed_keys.json print the frozen value,
the same-data rebuild (AM-10 script, AM-11 table_vpr; secondary only) and the corrected overlay value. Read-only."""
import json, re

K = json.load(open('research/revamp/design/am11_staging/am11_analyze_changed_keys.json', encoding='utf-8'))


def get(d, path):
    for part in [p for p in re.split(r'/(?![^\[]*\])', path) if p]:
        m = re.fullmatch(r'(.+)\[(\d+)\]', part)
        if m:
            d = d[m.group(1)][int(m.group(2))]
        else:
            d = d[part] if isinstance(d, dict) else d[int(part)]
    return d


def safe(d, p):
    try:
        return get(d, p)
    except (KeyError, IndexError, TypeError, ValueError) as e:
        return '<missing: %s>' % type(e).__name__


fa = json.load(open('runs/C02-main/analysis.json', encoding='utf-8'))
oa = json.load(open('runs/C02-am11-overlay/analysis.json', encoding='utf-8'))
fs = json.load(open('runs/C02-main/secondary.json', encoding='utf-8'))
rs = json.load(open('runs/C02-main-secondary-am10/secondary.json', encoding='utf-8'))
os_ = json.load(open('runs/C02-am11-overlay/secondary.json', encoding='utf-8'))
print('| file | path | frozen (runs/C02-main) | same-data rebuild (runs/C02-main-secondary-am10) | corrected (runs/C02-am11-overlay) |')
print('|---|---|---|---|---|')
for p in K['analysis.json']:
    print('| analysis.json | %s | %r | n/a | %r |' % (p, safe(fa, p), safe(oa, p)))
for p in K['secondary.json']:
    print('| secondary.json | %s | %r | %r | %r |' % (p, safe(fs, p), safe(rs, p), safe(os_, p)))

"""S13 numbers for the KBS supplement (PRP4-S36d writer). Run: python -I runs/C3-plan/s13_tables/make_s13_tables.py
Read-only on research/revamp/c3, research/revamp/design, analysis/revamp/c3 (imports the frozen modules; no network, no writes there).
Writes s13_tables.json and s13_tables.md next to this script."""
import sys, os, csv, json, glob, re, hashlib, statistics as st, collections
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'revamp', 'c3'))
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'revamp', 'main'))
import c3_signs as S, c3_validate as V
C3 = os.path.join(ROOT, 'research', 'revamp', 'c3'); DES = os.path.join(ROOT, 'research', 'revamp', 'design')
rd = lambda p: list(csv.DictReader(open(p, encoding='utf-8')))
elig = rd(os.path.join(DES, 'c3_eligibility_final.csv'))
pool = {r['id']: r for r in elig if not r['removal_reason']}
rej = rd(os.path.join(C3, 'C3_REJECTIONS.csv')); fr = {r['id']: r for r in rd(os.path.join(C3, 'C3_FRAMES.csv'))}
out = {}
# Table S15
rows = {}
by = collections.defaultdict(list)
for r in rej: by[r['reason']].append(r['id'])
def prof(ids):
    ns = [int(pool[i]['n']) for i in ids]; ps = [int(pool[i]['p']) for i in ids]; ne = [int(fr[i]['n_eligible']) for i in ids]
    t = collections.Counter(pool[i]['task'] for i in ids)
    return dict(tables=len(ids), clf=t['clf'], reg=t['reg'], rows_median=st.median(ns), rows_min=min(ns), rows_max=max(ns),
                feat_median=st.median(ps), feat_min=min(ps), feat_max=max(ps), eligible_columns=sum(ne))
for k, ids in by.items(): rows[k] = prof(ids)
rows['all'] = prof(list(pool))
out['table_S15'] = rows
# exclusions (R13 and m6)
out['exclusions'] = dict(collections.Counter(r['removal_reason'].split(':')[0] for r in elig if r['removal_reason'].split(':')[0] in
        ('study_table', 'development_table', 'previously_used_by_project', 'same_source_as_study_table', 'same_source_as_development_table',
         'same_source_as_previously_used', 'near_source_of')))
# V2 passages: recorded / card rule / perfect fetch
idx = {r['ref']: r for r in rd(os.path.join(C3, 'sources', 'INDEX.csv'))}
aliases = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd(os.path.join(C3, 'C3_ALIASES.csv')): aliases[r['id']][r['column']].append((r['alias'], r['rule']))
n = pf = collections.Counter(); perfect = collections.Counter(); card = collections.Counter(); recorded = collections.Counter()
for f in sorted(glob.glob(os.path.join(C3, 'validator_raw', '*_V2.json'))):
    tid = os.path.basename(f).split('_')[0]
    parsed = V.parse_output(open(f, 'rb').read())
    if not parsed: continue
    for e in parsed:
        if e.get('sign') in ('+', '-') and e['column'] in aliases[tid]:
            p = e['passage']; ok, why = S.passage_passes(p, aliases[tid][e['column']], '', [S.normalise(p)])
            perfect[why] += 1
            ref = V.source_ref(e.get('citation', ''))
            row = idx.get(ref) if ref else None
            if row is None: card['reference without DOI or URL'] += 1
            else:
                tp = row['text_path']; size = os.path.getsize(os.path.join(ROOT, tp)) if tp else 0
                card['source could not be obtained (HTTP 403 or script wall under 400 bytes)' if (row['outcome'] != 'ok' or size < 400) else 'source obtained'] += 1
out['v2_passages'] = dict(total=sum(perfect.values()), perfect_fetch=dict(perfect), card_rule=dict(card))
# V1 calls with zero reasoning tokens
z = c = 0
for f in glob.glob(os.path.join(C3, 'validator_raw', '*_V1.transcript.jsonl')):
    m = re.findall(r'"reasoning_output_tokens":\s*(\d+)', open(f, encoding='utf-8').read()); c += 1
    z += bool(m) and int(m[-1]) == 0
out['v1_reasoning_zero'] = dict(calls=c, zero=z)
# stage-A re-hash
bad = tot = 0
for line in open(os.path.join(C3, 'C3_STAGE_A.sha256'), encoding='utf-8'):
    line = line.strip(chr(10)+chr(13))
    if not line.strip(): continue
    h, p = re.split(r' [* ]', line, maxsplit=1); tot += 1
    fp = os.path.join(ROOT, p)
    if not os.path.exists(fp) or hashlib.sha256(open(fp, 'rb').read()).hexdigest() != h: bad += 1
out['stageA_rehash'] = dict(files=tot, mismatches=bad)
json.dump(out, open(os.path.join(os.path.dirname(__file__), 's13_tables.json'), 'w'), indent=1)
open(os.path.join(os.path.dirname(__file__), 's13_tables.md'), 'w').write('```json\n' + json.dumps(out, indent=1) + '\n```\n')
print(json.dumps(out, indent=1))

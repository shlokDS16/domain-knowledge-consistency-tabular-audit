"""Descriptive AM-17 TabICLv2 audit over the fixed 14-table tier-A set."""
from __future__ import annotations
import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import analyze_main as AM
import analyze_am16 as A16
from analyze_am16 import sign_counts, signed_h1_reference
from endpoints import price
from stats_exact import hodges_lehmann, hl_interval

TABLES=("1050","1068","1480","1510","44972","1590","42192","46919","46932","UCI-304","196","982","46929","46950")
RERUN=("196","982","46929","46950")
OLD=tuple(t for t in TABLES if t not in RERUN)
SEEDS=(0,1,2); ARMS=("A13","A13r_pava","A13r_sort","A13r_a15"); ANCHOR=.05

def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()
def _vpr(df, arm, tables=TABLES): return AM.table_vpr(df,arm,tables)
def h1_reference(path):
    """Use AM-16's parser for its fixed ten, then extend only the table filter for four added tables."""
    values=signed_h1_reference(path)
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        values.update({r['table']:float(r['rate']) for r in csv.DictReader(f) if r.get('model')=='TabPFN-3.5' and r.get('table') in RERUN})
    return values
def self_checks(df, reference, complete_tables=TABLES, include_b=True):
    a1,_=_vpr(df,"A1")
    bad={t:{"computed":a1.get(t),"signed":reference.get(t)} for t in TABLES if t not in A16.SIGNED_H1_ALLOWLIST and (t not in a1 or t not in reference or not np.isclose(a1[t],reference[t],atol=A16.SIGNED_H1_TOLERANCE,rtol=0))}
    diffs=[abs(a1[t]-reference[t]) for t in TABLES if t in a1 and t in reference]
    b={}
    for t in complete_tables if include_b else ():
        x=df[(df.table==t)&(df.arm=="A1")&(df.metric=="vpr")]; want=set(x.feature.dropna().unique())
        y=df[(df.table==t)&(df.arm=="A13")&(df.metric=="vpr")]; got={f:set(y[y.feature==f].seed.tolist()) for f in y.feature.dropna().unique()}
        if set(got)!=want or any(set(SEEDS)-ss for ss in got.values()): b[t]={"expected_features":sorted(want),"actual_features":sorted(got)}
    return {"a":{"passed":not bad,"mismatches":bad,"max_abs_diff":max(diffs) if diffs else 0.},"b":{"passed":not b,"mismatches":b}}

def readings(k,n,missing=(),am16_band1=True):
    band=1 if n and 5*k>=4*n else 2 if n and 2*k>=n else 3
    s={1:f"Exploratory: TabICLv2 also exceeds the 0.05 anchor on {k} of {n} tier-A tables, so the violation is not specific to TabPFN-3.5.",2:f"Exploratory: TabICLv2 exceeds the anchor on {k} of {n} tier-A tables; the level of violation varies by model.",3:f"Exploratory: TabICLv2 exceeds the anchor on only {k} of {n} tables; the level of violation is model-dependent and the confirmatory finding stays limited to TabPFN-3.5."}[band]
    if n<14:
        if band==1: s=f"Exploratory: TabICLv2 also exceeds the 0.05 anchor on {k} of the {n} evaluable of the 14 tier-A tables, so the violation is not specific to TabPFN-3.5."
        elif band==2: s=f"Exploratory: TabICLv2 exceeds the anchor on {k} of the {n} evaluable of the 14 tier-A tables; the level of violation varies by model."
        else: s=f"Exploratory: TabICLv2 exceeds the anchor on only {k} of the {n} evaluable of the 14 tier-A tables; the level of violation is model-dependent and the confirmatory finding stays limited to TabPFN-3.5."
        s+=f" {', '.join(missing) or 'none'} not run or not evaluable."
    s += f" The 10-table AM-16 value (9 of 10) and the 14-table value ({k} of {n}) fall in the same band." if am16_band1 and band==1 else f" Adding the four rerun tables moves TabICLv2 from 9 of 10 to {k} of {n}; the 10-table statement does not carry over to the full tier-A set."
    return s

def analyze(df, hashes, reference, am16_ref, pre_df=None, not_run=(), complete_tables=TABLES):
    chk=self_checks(df,reference,complete_tables)
    if not all(v['passed'] for v in chk.values()): raise ValueError(json.dumps(chk))
    vals={a:_vpr(df,a)[0] for a in ARMS}; base=vals['A13']; dropped=[t for t in TABLES if t not in base and t not in not_run]
    g1=list(base.values()); n=len(g1); k=sum(v>ANCHOR for v in g1)
    dif={t:base[t]-reference[t] for t in base if t in reference}; sc=sign_counts(dif)
    G={"G1":{"k":k,"n":n,"rate":k/n if n else None,"hl":hodges_lehmann(g1),"interval":hl_interval(g1) if n>=6 else None,"per_table":base},"G2":{**sc,"n2":sc['n'],"median":float(np.median(list(dif.values()))) if dif else None,"per_table":dif},"G3":{},"G4":{}}
    for arm in ARMS[1:]:
        v=vals[arm]; G['G3'][arm]={"median":float(np.median(list(v.values()))) if v else None,"at_or_below_0_05":sum(x<=ANCHOR for x in v.values()),"n":len(v),"per_table":v}
        ps={}; excluded=[]
        for t in set(v)&set(base):
            sub=df[(df.table==t)&(df.arm.isin([arm,'A13']))&(df.metric=='loss')]; arr={a:sub[sub.arm==a].value.to_numpy(float) for a in (arm,'A13')}
            if any(not len(x) or not np.isfinite(x).all() for x in arr.values()): excluded.append(t)
            else: ps[t]=price(float(arr[arm].mean()),float(arr['A13'].mean()))
        G['G4'][arm]={"median":float(np.median(list(ps.values()))) if ps else None,"n":len(ps),"per_table":ps,"excluded_nan_loss":sorted(excluded)}
    pre={t:_vpr(pre_df,'A13',(t,))[0].get(t) for t in RERUN} if pre_df is not None else {}
    corr={t:base[t] for t in RERUN if t in base}; m=len(corr); j=sum(x>ANCHOR for x in corr.values()); below=sorted(t for t,x in corr.items() if x<=ANCHOR)
    crossings=sorted(t for t,x in corr.items() if t in pre and pre[t] is not None and ((pre[t]>.05)!=(x>.05)))
    g5=f"Exploratory: On the four tables rerun with the corrected neighbour set, TabICLv2 exceeds the anchor on {j} of {m}." if m else None
    if g5 and below:g5+=f" At or below 0.05: {', '.join(below)}."
    if g5 and crossings:g5+=f" Pre-correction and corrected values cross 0.05 on: {', '.join(crossings)}."
    diffs16={t:abs(base[t]-am16_ref['per_table']['A13'][t]) for t in OLD if t in base and t in am16_ref['per_table']['A13']}
    if any(d>1e-12 for d in diffs16.values()): raise ValueError(json.dumps({"e":{"passed":False,"mismatches":diffs16}}))
    missing=sorted(set(dropped)|set(not_run))
    reasons={}
    for t in dropped:
        sub=df[(df.table==t)&(df.arm=='A13')&(df.metric=='vpr')]; seeds=sorted(set(sub.seed.tolist()))
        reasons[t]=f"incomplete A13 seeds; present {seeds}, required {list(SEEDS)}" if len(seeds)<3 else "no evaluable A13 feature after table_vpr aggregation"
    return {"table_set":list(TABLES),"not_evaluable":[{"table":t,"reason":reasons[t]} for t in dropped],"not_run":[{"table":t,"reason":"not run (cost)"} for t in not_run],"self_checks":chk,"input_md5":hashes,"per_table":vals,"estimands":G,"G5":{"m":m,"j":j,"corrected":corr,"pre_correction_superseded":pre,"crossings":crossings,"sentence":g5},"reading":readings(k,n,missing) if m else None,"self_check_e":{"passed":True,"max_abs_diff":max(diffs16.values(),default=0.)}}

def norm_keys(d):
    """Plan check (c): relative paths normalised to forward slashes on both sides (am16.json keys use backslashes)."""
    return {str(k).replace("\\", "/"): v for k, v in d.items()}


def checks_c_d(hashes, rerun_tables=()):
    """Input identity/provenance checks; absent units are reported as incomplete, never passed."""
    am16=json.loads((ROOT/'runs/C02-am16/am16.json').read_text(encoding='utf-8'))
    c_bad={}; expected=norm_keys(am16.get('input_md5',{})); got_all=norm_keys(hashes)
    for t in OLD:
        for s in SEEDS:
            rel=f"runs/C02-main/results/{t}__s{s}__a13.json"
            got,exp=got_all.get(rel),expected.get(rel)
            if got is None or exp is None or got!=exp: c_bad[rel]={"got":got,"expected":exp}
    d_bad={}; meta_path=ROOT/'runs/C02-am17/run_meta.json'
    for t in rerun_tables:
        for s in SEEDS:
            p=ROOT/'runs/C02-am17/results'/f'{t}__s{s}__a13.json'
            if not p.is_file(): continue
            j=json.loads(p.read_text(encoding='utf-8')); floor=ROOT/'runs/C02-am11/floors'/f'{t}.json'; local=ROOT/'runs/C02-am17/floors'/f'{t}.json'
            fj=json.loads(floor.read_text(encoding='utf-8')) if floor.is_file() else {}
            problems={}
            if j.get('device')!='cuda':problems['device']=j.get('device')
            if j.get('item')!='a13':problems['item']=j.get('item')
            if j.get('flat_floor_used')!=fj.get('floor_abs_p99'):problems['flat_floor_used']={"got":j.get('flat_floor_used'),"expected":fj.get('floor_abs_p99')}
            if not local.is_file() or not floor.is_file() or md5(local)!=md5(floor):problems['floor_md5_mismatch']=True
            if problems:d_bad[str(p.relative_to(ROOT))]=problems
    am11_metas=sorted((ROOT/'runs/C02-am11').glob('run_meta*.json'))
    am17_metas=sorted((ROOT/'runs/C02-am17').glob('run_meta*.json'))
    reference_meta={}
    for p in am11_metas:
        try:
            j=json.loads(p.read_text(encoding='utf-8')); reference_meta[(j.get('config_md5'),j.get('constants_md5'))]=True
        except Exception: continue
    for p in am17_metas:
        try:
            j=json.loads(p.read_text(encoding='utf-8'))
            if not reference_meta.get((j.get('config_md5'),j.get('constants_md5'))): d_bad[str(p.relative_to(ROOT))]={"run_meta_hashes":{"config_md5":j.get('config_md5'),"constants_md5":j.get('constants_md5')}}
        except Exception as e: d_bad[str(p.relative_to(ROOT))]={"run_meta_error":str(e)}
    try:
        proc=subprocess.run([sys.executable,'-I',str(ROOT/'tools/freeze_c02.py'),'--verify'],cwd=ROOT,capture_output=True,text=True)
        freeze={"passed":proc.returncode==0,"returncode":proc.returncode,"output":(proc.stdout+proc.stderr)[-2000:]}
    except Exception as e: freeze={"passed":False,"error":str(e)}
    return {"c":{"passed":not c_bad,"mismatches":c_bad},"d":{"passed":not d_bad,"mismatches":d_bad,"freeze_verify":freeze}}

def render_markdown(result):
    g=result['estimands']; one=g['G1']; ci=one['interval']
    interval=(f"HL {one['hl']:.6g}; exact 95% interval [{ci['lo']:.6g}, {ci['hi']:.6g}], achieved coverage {ci['coverage']:.4g}." if ci else "HL interval not reported (n < 6).")
    lines=["# AM-17 exploratory analysis", "", f"G-1: {one['k']} of {one['n']} above 0.05. {interval}"]
    if result['reading']: lines += ["",result['reading']]
    two=g['G2']; lines += ["",f"G-2: above {two['above']}, below {two['below']}, ties {two['ties']} (n2={two['n2']}); median difference {two['median']}. "]
    for arm,v in g['G3'].items(): lines.append(f"G-3 {arm}: median {v['median']}; at or below 0.05: {v['at_or_below_0_05']} of {v['n']}.")
    for arm,v in g['G4'].items(): lines.append(f"G-4 {arm}: median repair price {v['median']} over {v['n']} tables.")
    if result['G5']['sentence']: lines += ["",result['G5']['sentence']]
    return "\n".join(lines)+"\n"

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='runs/C02-am17'); ap.add_argument('--dry-run',action='store_true'); a=ap.parse_args(argv)
    dirs={t:ROOT/'runs'/('C02-am17' if t in RERUN else 'C02-main') for t in TABLES}
    files=[dirs[t]/'results'/f'{t}__s{s}__a13.json' for t in TABLES for s in SEEDS]
    pre_files=[ROOT/'runs/C02-main/results'/f'{t}__s{s}__a13.json' for t in RERUN for s in SEEDS]
    existing=sorted(set(p for p in files+pre_files if p.is_file())); hashes={p.relative_to(ROOT).as_posix():md5(p) for p in existing}
    if a.dry_run:
        for p in existing: print(f"{p.relative_to(ROOT)} {md5(p)}")
        try:
            df=AM.load_rows(ROOT/'runs/C02-am11-overlay'); ref=h1_reference(ROOT/'runs/C02-fig-h1-per-table/per_table.csv'); checks={"a":self_checks(df,ref,include_b=False)['a'],**checks_c_d(hashes,[t for t in RERUN if any(p.name.startswith(t+'__') and p.parent.parent.name=='C02-am17' for p in existing)])}; print(json.dumps(checks,indent=2))
        except Exception as e: print(json.dumps({"a/c/d":"incomplete inputs", "error":str(e)},indent=2))
        return 0
    miss=[str(p) for p in files if not p.is_file() and p.parent.parent.name!='C02-am17']
    # Missing rerun units are permitted and surfaced as not-run/not-evaluable.
    df=AM.load_rows(ROOT/'runs/C02-main'); rr=AM.load_rows(ROOT/'runs/C02-am17'); overlay=AM.load_rows(ROOT/'runs/C02-am11-overlay')
    pd=__import__('pandas'); df=df[(df.table.isin(OLD))&(df.arm!='A1')]; rr=rr[rr.arm!='A1']; overlay=overlay[(overlay.table.isin(TABLES))&(overlay.arm=='A1')]
    df=pd.concat([df,rr,overlay],ignore_index=True)
    ref=h1_reference(ROOT/'runs/C02-fig-h1-per-table/per_table.csv'); am16=json.loads((ROOT/'runs/C02-am16/am16.json').read_text(encoding='utf-8'))
    pre=AM.load_rows(ROOT/'runs/C02-main'); pre=pre[pre.table.isin(RERUN)]
    run_checks=checks_c_d(hashes,[t for t in RERUN if all((ROOT/'runs/C02-am17/results'/f'{t}__s{s}__a13.json').is_file() for s in SEEDS)])
    if not run_checks['c']['passed'] or not run_checks['d']['passed']:
        print(json.dumps(run_checks,indent=2),file=sys.stderr); return 2
    complete=[t for t in TABLES if t in OLD or all((ROOT/'runs/C02-am17/results'/f'{t}__s{s}__a13.json').is_file() for s in SEEDS)]
    never_started=[t for t in RERUN if not any((ROOT/'runs/C02-am17/results'/f'{t}__s{s}__a13.json').is_file() for s in SEEDS)]
    try: result=analyze(df,hashes,ref,am16,pre,never_started,complete)
    except ValueError as e: print(str(e),file=sys.stderr); return 2
    result['self_checks'].update(run_checks)
    Path(a.out).mkdir(parents=True,exist_ok=True); out=Path(a.out)
    (out/'am17.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8'); (out/'AM17.md').write_text(render_markdown(result) if result['reading'] else '# AM-17 exploratory analysis\n\nNo AM-17 rerun units completed; the AM-16 result stands unchanged.\n',encoding='utf-8')
    with (out/'am17_figure.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['table','tabpfn35_vpr','tabicl_v2_vpr'])
        for t in TABLES:w.writerow([t,ref.get(t,''),result['per_table']['A13'].get(t,'')])
    return 0
if __name__=='__main__': raise SystemExit(main())

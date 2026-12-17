import json,glob,sys,numpy as np
sys.path.insert(0,'analysis/revamp/main')
import stats_exact as SE
R='runs/C02-am15-rule/results/'
arms={'A1':'tfm_grid','A2':'tfm_grid','A4':'gbdt_lgb','A6':'gbdt_xgb','A17':'gbdt_cat'}
def pool(vals,cnt,task):
    v=np.array(vals);c=np.array(cnt,float)
    return float(np.sqrt((v**2*c).sum()/c.sum())) if task=='reg' else float((v*c).sum()/c.sum())
units={}
for p in sorted(glob.glob(R+'*.json')):
    u=json.load(open(p));t,s=str(u['table']),int(u['seed'])
    F=sorted(u['folds'],key=lambda f:f['fold']);assert len(F)==5 and all(f['status']=='complete' for f in F)
    task=F[0]['task'];cnt=[f['outer_n'] for f in F]
    # frozen
    dev={}
    for a,item in arms.items():
        fr=json.load(open(f'runs/C02-main/results/{t}__s{s}__{item}.json'))['rows']
        L=[r['value'] for r in fr if r.get('arm')==a and r.get('metric')=='loss' and r.get('fold')==-1][0]
        # my own re-pool from fold losses
        mine=pool([f['outer_losses'][a] for f in F],cnt,task)
        dev[a]=(abs(np.log(mine/L)),abs(np.log(u['rerun_pooled'][a]/L)),abs(np.log(mine/u['rerun_pooled'][a])))
    # disjointness
    for f in F:
        i,v,o=map(set,(f['inner_fit_ids'],f['inner_val_ids'],f['outer_test_ids']))
        assert not(i&v or i&o or v&o)
        r=f['rule']
        assert r['inner_fit_ids']==f['inner_fit_ids']
        # rule recompute
        G=min(['A4','A6','A17'],key=lambda a:f['inner_losses'][a]) if all(a in f['inner_losses'] for a in ['A4','A6','A17']) else None
        assert r['G']==G or G is None,(t,s,f['fold'],r['G'],G)
        Rr='A2' if f['inner_losses']['A2']<=f['inner_losses'][r['G']] else r['G']
        assert r['R']==Rr,(t,s,f['fold'])
    units[(t,s)]=dict(F=F,task=task,cnt=cnt,dev=dev)
    print(t,s,task,'n',u['n_rows'],'sumcnt',sum(cnt),'maxdev(mine vs frozen) A2 %.2e A1 %.2e trees %.1e | rerun-vs-mine %.1e'%(dev['A2'][0],dev['A1'][0],max(dev[a][0] for a in('A4','A6','A17')),max(d[2] for d in dev.values())))
def L(u,act):
    F=u['F'];v=[]
    for f in F:
        ch=f['rule'][act] if act in('R','G') else act
        v.append(f['outer_losses'][ch])
    return pool(v,u['cnt'],u['task'])
res={}
for tol in (1e-3,1e-2):
    per={}
    for t in sorted({k[0] for k in units}):
        ss=[s for s in(0,1,2) if (t,s) in units and all(units[(t,s)]['dev'][a][0]<= (tol if a in('A1','A2') else 1e-6) for a in arms)]
        if len(ss)<3: print(tol,'excl',t,ss);continue
        lr=np.array([L(units[(t,s)],'R') for s in ss]);lt=np.array([L(units[(t,s)],'A2') for s in ss]);lg=np.array([L(units[(t,s)],'G') for s in ss])
        orc='A2' if lt.mean()<=lg.mean()+1e-12 else 'G';lo=lt if orc=='A2' else lg
        per[t]=dict(orc=orc,reg=np.mean(np.log(lr/lo)),T=np.mean(np.log(lt/lo)),G=np.mean(np.log(lg/lo)),RT=np.mean(np.log(lr/lt)),RG=np.mean(np.log(lr/lg)))
    reg=[v['reg'] for v in per.values()]
    print(tol,len(per),SE.hl_interval(np.array(reg),0.90))
    if tol==1e-3:
        for k in('T','G'):print(k,SE.hl_interval(np.array([v[k] for v in per.values()]),0.90))
        for k in('RT','RG'):
            x=np.array([v[k] for v in per.values()]);print(k,SE.hl_interval(x,0.95),SE.signed_rank_exact(x,'two-sided'))
        print({t:(v['orc'],round(v['reg'],5)) for t,v in per.items()})
        print('thr',np.log(1.01),np.log(1.02),np.log(1.005))

print('=== overlay anchor')
O='runs/C02-am11-overlay/results/'
import os
odev={}
for (t,s),u in units.items():
    d={}
    for a,item in arms.items():
        p=f'{O}{t}__s{s}__{item}.json'
        if not os.path.exists(p): d[a]=None;continue
        rows=json.load(open(p))['rows']
        v=[r['value'] for r in rows if r.get('arm')==a and r.get('metric')=='loss' and r.get('fold')==-1]
        mine=pool([f['outer_losses'][a] for f in u['F']],u['cnt'],u['task'])
        d[a]=abs(np.log(mine/v[0])) if v else None
    odev[(t,s)]=d
missing=[(k,a) for k,d in odev.items() for a,x in d.items() if x is None]
print('missing overlay anchors',len(missing),missing[:6])
print('max overlay dev TFM',max(x for d in odev.values() for a,x in d.items() if x is not None and a in('A1','A2')),'trees',max(x for d in odev.values() for a,x in d.items() if x is not None and a not in('A1','A2')))
per={}
for t in sorted({k[0] for k in units}):
    ss=[0,1,2]
    lr=np.array([L(units[(t,s)],'R') for s in ss]);lt=np.array([L(units[(t,s)],'A2') for s in ss]);lg=np.array([L(units[(t,s)],'G') for s in ss])
    orc='A2' if lt.mean()<=lg.mean()+1e-12 else 'G';lo=lt if orc=='A2' else lg
    per[t]=(orc,np.mean(np.log(lr/lo)),np.mean(np.log(lt/lo)),np.mean(np.log(lg/lo)))
print({t:(v[0],round(v[1],5)) for t,v in per.items() if t in('982','46929')})
for i,n in ((1,'R'),(2,'T'),(3,'G')):
    print(n,SE.hl_interval(np.array([v[i] for v in per.values()]),0.90))
# R vs T / R vs G

# dump
def hv(x,l):return SE.hl_interval(np.array(x),l)
primary_tabs=[t for t in per if t not in('982','46929')]
out=dict(author='PRP4-S31-stat independent recomputation',script='runs/C02-am15-rule/stat_check_s31.py',
 plan_literal=dict(anchor='runs/C02-main fold -1 rows',m=9,tables=primary_tabs,
   regret=hv([per[t][1] for t in primary_tabs],.90),always_T=hv([per[t][2] for t in primary_tabs],.90),always_G=hv([per[t][3] for t in primary_tabs],.90)),
 overlay_anchor_sensitivity=dict(anchor='runs/C02-am11-overlay fold -1 rows (AM-11 corrected neighbour set)',m=11,
   max_delta_all_33_units_all_arms=max(x for d in odev.values() for x in d.values()),
   regret=hv([v[1] for v in per.values()],.90),always_T=hv([v[2] for v in per.values()],.90),always_G=hv([v[3] for v in per.values()],.90),
   per_table={t:dict(oracle=v[0],regret=float(v[1])) for t,v in per.items()},thr_log102=float(np.log(1.02)),thr_log101=float(np.log(1.01))),
 frozen_anchor_deltas_A2={f'{t}_s{s}':float(units[(t,s)]['dev']['A2'][0]) for (t,s) in units if t in('982','46929')},
 overlay_anchor_deltas_A2={f'{t}_s{s}':float(odev[(t,s)]['A2']) for (t,s) in units if t in('982','46929')})
json.dump(out,open('runs/C02-am15-rule/stat_check_s31.json','w'),indent=1,default=float)
print(out['plan_literal']['regret'])

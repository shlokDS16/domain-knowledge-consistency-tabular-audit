import sys, json, itertools, math, csv
from pathlib import Path
import numpy as np
ROOT=Path("C:/Users/Shlok/Downloads/research paper for proctor/Research paper proctor 4")
sys.path.insert(0,str(ROOT/"analysis/revamp/main"))
import analyze_main as AM
from roster import load_config, tier_a_tables
cfg=load_config(str(ROOT/"analysis/revamp/main/main_config.json"))
run=str(ROOT/"runs/C02-main")
df=AM.load_rows(run)
sf=ROOT/cfg["sign_file"]
sign_rows=list(csv.DictReader(open(sf,encoding="utf-8")))
data=AM.build_data(df,run,cfg,sign_rows)
cls=dict(tier_a_tables(cfg))
# ---- own stats ----
def walsh(x):
    x=np.asarray(x,float); return np.sort([(x[i]+x[j])/2 for i in range(len(x)) for j in range(i,len(x))])
def hl(x): return float(np.median(walsh(x)))
def tcdf(m):
    mx=m*(m+1)//2; c=[0]*(mx+1); c[0]=1
    for r in range(1,m+1):
        n=c[:]
        for s in range(r,mx+1): n[s]+=c[s-r]
        c=n
    return np.cumsum(c)/2**m
def ci(x):
    x=np.asarray(x,float); m=len(x); w=walsh(x); M=m*(m+1)//2; cd=tcdf(m)
    c=-1
    for k in range(M+1):
        if cd[k]<=0.025: c=k
        else: break
    if c<0: return w[0],w[-1],1-2**(1-m)
    return w[c], w[M-c-1], 1-2*cd[c]
def sr_p(d,alt):
    d=np.asarray(d,float); d=d[d!=0]; m=len(d)
    from scipy.stats import rankdata
    r=rankdata(np.abs(d)); r2=np.rint(2*r).astype(int); obs=r2[d>0].sum()
    # exact by DP on doubled ranks
    tot=int(r2.sum()); cnt=np.zeros(tot+1); cnt[0]=1
    for v in r2:
        new=cnt.copy(); new[v:]+=cnt[:tot+1-v]; cnt=new
    cum=np.cumsum(cnt)/2**m
    ple=cum[obs]; pge=1-(cum[obs-1] if obs>0 else 0)
    return {'less':ple,'greater':pge,'two':min(1,2*min(ple,pge))}[alt], m
out={}
spec={'H1':(data['H1'],0.05,'greater'),'H1c':(data['H1c'],0.0,'two'),'H2b':(data['H2b'],0.0,'less')}
ps={}
for h,(v,null,alt) in spec.items():
    x=np.array(list(v.values())); lo,hi,cov=ci(x)
    p,m=sr_p(x-null,alt); ps[h]=p
    out[h]=dict(m=len(x),m_nz=m,est=hl(x),lo=lo,hi=hi,cov=cov,p=p,n_above=int((x>0.05).sum()) if h=='H1' else None,
                tables=sorted(v))
    print(h,{k:(round(a,6) if isinstance(a,float) else a) for k,a in out[h].items() if k!='tables'})
# Holm
order=sorted(ps,key=ps.get); k=len(order); rej=True
for i,h in enumerate(order):
    thr=0.05/(k-i); rej=rej and ps[h]<=thr; print('holm',h,ps[h],thr,rej)
# sensitivities
def sens(h,keep=None,drop=()):
    v=spec[h][0]; xs=[a for t,a in v.items() if (keep is None or t in keep) and t not in drop]
    lo,hi,cov=ci(xs); return round(hl(xs),4),round(lo,4),round(hi,4),len(xs),round(cov*100,1)
D=[t for t in cls if cls[t]=='D']; B=[t for t in cls if cls[t]=='B']
for h in spec:
    for name,kw in [('without_46929',dict(drop=('46929',))),('without_UCI-304',dict(drop=('UCI-304',))),('without_46919',dict(drop=('46919',))),
                    ('D_only',dict(keep=D)),('B_only',dict(keep=B)),('without_terms',dict(drop=('46929','42192','46932')))]:
        print(h,name,sens(h,**kw))
for h,key in [('H1','H1_tol'),('H1c','H1c_tol'),('H2b','H2b_minA4A6')]:
    x=list(data[key].values()); lo,hi,cov=ci(x); print(h,key,round(hl(x),4),round(lo,4),round(hi,4),len(x),round(cov*100,1))
cap=json.load(open(ROOT/"analysis/revamp/main/table_meta.json")).get("capped_tables")
x=[a for t,a in data['H2b'].items() if t not in cap]; lo,hi,cov=ci(x); print('H2b uncapped',round(hl(x),4),round(lo,4),round(hi,4),len(x),round(cov*100,1))
print('table values'); 
for h in spec: print(h,{t:round(a,4) for t,a in spec[h][0].items()})
print('A3 n>0.05',sum(1 for a in data['A3_vpr'].values() if a>0.05), 'm',len(data['A3_vpr']))
print('dropped',data['dropped'])
print('E6',{t:round(a,3) for t,a in data['H1_e6'].items()})
# k strata
k=data['k_of']; 
for nm,f in (('k=1',lambda a:a==1),('k=2',lambda a:a==2),('k>=3',lambda a:a>=3)):
    v=[a for t,a in data['H2b'].items() if f(k[t])]; print(nm,len(v),round(float(np.median(v)),4),round(hl(v),4),sum(1 for a in v if a<0))
print('capped',cap)
print('d>0 H2b',[t for t,a in data['H2b'].items() if a>0])
json.dump({h:{k:v for k,v in o.items()} for h,o in out.items()},open(ROOT/"runs/C02-main/stat_check_S20/recompute_out.json","w"),default=float,indent=1)
print('---extras')
print('k64',data.get('k64'))
print('alt present',[k for k in data if 'alt' in k], 'tables high-floor', {t:v for t,v in data.get('H1_alt',{}).items() if abs(v-data['H1'][t])>1e-12})
a3=data['A3_vpr']; print('A3 >0.05 over H1c tables', sum(1 for t in data['H1c'] if a3[t]>0.05), len(data['H1c']), {t:round(a3[t],3) for t in a3})
print('seed0 med', float(np.median(list(data['H1_seed0'].values()))), 'e6 n>0.05', sum(1 for a in data['H1_e6'].values() if a>0.05), 'e6 m',len(data['H1_e6']), 'e6 HL', hl(list(data['H1_e6'].values())), ci(list(data['H1_e6'].values())))
print('A2 e1b',{t:round(a,4) for t,a in data['A2_e1b'].items()}, hl(list(data['A2_e1b'].values())))
print('exp pct', [round((math.exp(v)-1)*100,2) for v in (-0.0163337,-0.0438577,0.0101671)])

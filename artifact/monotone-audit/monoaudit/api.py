from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

# Paper C02 source methods are reproduced in _paper.py; see TOOL_LOG.md.
def _pava(y, increasing=True):
    y=np.asarray(y,float)
    if not increasing: return -_pava(-y,True)
    vals=[]; weights=[]
    for v in y:
        vals.append(v); weights.append(1)
        while len(vals)>1 and vals[-2]>vals[-1]:
            v2,w2=vals.pop(),weights.pop(); v1,w1=vals.pop(),weights.pop()
            vals.append((v1*w1+v2*w2)/(w1+w2)); weights.append(w1+w2)
    return np.repeat(vals,weights)

def _grid(Xtr,Xq,col,k=50,n=21,lo=.05,hi=.95):
    A=np.asarray(Xtr,float); B=np.asarray(Xq,float)
    mu=A.mean(0); sd=np.where(A.std(0)==0,1,A.std(0)); An=(A-mu)/sd; Bn=(B-mu)/sd
    keep=np.arange(A.shape[1])!=col; an=An[:,keep]; bn=Bn[:,keep]
    d=((bn*bn).sum(1)[:,None]+(an*an).sum(1)[None,:]-2*bn@an.T)
    kk=min(k,len(A)); inds=np.argpartition(d,kk-1,axis=1)[:,:kk]
    q=np.quantile(A[inds,col],np.linspace(lo,hi,n),axis=1).T
    return np.sort(np.column_stack([q,B[:,col]]),axis=1)

def _vpr(x,f,sign,tol=.001,min_pairs=5,floor=None):
    pairs=viol=0; mass=0.; incl=excl=0
    for xx,ff in zip(x,f):
        order=np.argsort(xx,kind='stable'); xx=xx[order]; ff=ff[order]
        keep=np.r_[True,np.diff(xx)>0]; xx=xx[keep]; ff=ff[keep]
        m=len(xx)-1
        if m<max(min_pairs,1): excl+=1; continue
        rg=float(ff.max()-ff.min())
        if floor is not None and rg<100*floor: excl+=1; continue  # flat row: range below 100 x jitter floor (Methods)
        incl+=1; pairs+=m
        if rg>0:
            d=np.diff(ff)*sign; threshold=tol*rg
            bad=d < -threshold; viol+=int(bad.sum())
            mass+=float(np.maximum(0.,-d-threshold).sum()/rg)
    return dict(n_rows=len(x),n_incl=incl,n_excl=excl,pairs=pairs,viol_pairs=viol,mass_sum=mass,vpr=viol/pairs if pairs else float('nan'),mass=mass/pairs if pairs else float('nan'),excl_share=excl/max(len(x),1))

@dataclass
class Report:
    features: dict
    aggregate: dict
    settings: dict
    def to_json(self, **kwargs): return json.dumps({'features':self.features,'aggregate':self.aggregate,'settings':self.settings},indent=2,allow_nan=True,**kwargs)
    def to_markdown(self):
        lines=['# Monotonicity audit','','| Feature | Direction | VPR | Violation mass | Pairs | Excluded rows |','|---|---:|---:|---:|---:|---:|']
        for name,row in self.features.items(): lines.append(f"| {name} | {row['direction']:+d} | {row['vpr']:.6g} | {row['mass']:.6g} | {row['pairs']} | {row['n_excl']} |")
        lines += ['',f"**Median feature VPR:** {self.aggregate['median_feature_vpr']:.6g}",'',f"Settings: {json.dumps(self.settings,sort_keys=True)}"]
        return '\n'.join(lines)+'\n'

def _predictor(model, predict_proba=False):
    fn=model if callable(model) else (model.predict_proba if predict_proba else model.predict)
    def call(X):
        y=np.asarray(fn(X))
        if predict_proba and y.ndim==2: y=y[:,1]
        return y.reshape(-1).astype(float)
    return call

def audit(model, data, spec, *, train=None, k=50, n_grid=21, lo=.05, hi=.95, tol=.001, min_pairs=5, predict_proba=False, folds=None, seeds=None, jitter_floor=None):
    """Audit documented feature directions. `data` is the probe frame; train defaults to data.

    `jitter_floor` (optional): the model's measured numerical jitter floor; rows whose output range is below 100 times it are
    excluded as flat, as in the paper's Methods. Neighbours use Euclidean distance on standardised numeric columns only.
    """
    Xq=np.asarray(data,float); Xtr=np.asarray(data if train is None else train,float)
    names=list(data.columns) if hasattr(data,'columns') else [str(i) for i in range(Xq.shape[1])]
    directions={names.index(key) if isinstance(key,str) else int(key):int(val) for key,val in dict(spec).items()}
    if any(v not in (-1,1) for v in directions.values()): raise ValueError('directions must be +1 or -1')
    pred=_predictor(model,predict_proba); results={}
    for col,sign in directions.items():
        grid=_grid(Xtr,Xq,col,k,n_grid,lo,hi); big=np.repeat(Xq,grid.shape[1],axis=0); big[:,col]=grid.ravel()
        big_input=pd.DataFrame(big,columns=names) if hasattr(data,'columns') else big
        curves=pred(big_input).reshape(grid.shape); results[names[col]]={'direction':sign,**_vpr(grid,curves,sign,tol,min_pairs,jitter_floor)}
    values=[r['vpr'] for r in results.values() if np.isfinite(r['vpr'])]
    agg={'median_feature_vpr':float(np.median(values)) if values else float('nan'),'features':len(values)}
    if folds is not None or seeds is not None: agg.update({'folds':folds,'seeds':seeds})
    return Report(results,agg,dict(k=k,n_grid=n_grid,quantile_range=[lo,hi],tolerance=tol,min_pairs=min_pairs,jitter_floor=jitter_floor,distance='euclidean, standardised numeric columns',aggregation='pool pairs within audit; explicit aggregate_reports pools folds, averages seeds per feature, then takes median features'))

def aggregate_reports(seed_reports):
    """Aggregate ``{seed: [fold_report, ...]}`` using pooled fold pairs, mean seeds per feature, then median features.

    All reports must use the same documented features and audit settings. A single ``audit`` cannot infer folds or model seeds;
    callers explicitly provide their independently generated reports here.
    """
    seed_values={}; combined={}
    for seed, reports in seed_reports.items():
        names=set(reports[0].features)
        if any(set(r.features)!=names for r in reports): raise ValueError('fold reports must contain identical features')
        seed_values[seed]={}
        for name in names:
            rows=[r.features[name] for r in reports]; pairs=sum(r['pairs'] for r in rows); viol=sum(r['viol_pairs'] for r in rows)
            seed_values[seed][name]=viol/pairs if pairs else float('nan')
    names=set(next(iter(seed_reports.values()))[0].features)
    for name in names:
        vals=[v[name] for v in seed_values.values() if np.isfinite(v[name])]
        combined[name]={'mean_seed_vpr':float(np.mean(vals)) if vals else float('nan'),'seed_vpr':vals}
    vals=[v['mean_seed_vpr'] for v in combined.values() if np.isfinite(v['mean_seed_vpr'])]
    return {'features':combined,'median_feature_vpr':float(np.median(vals)) if vals else float('nan'),'n_seeds':len(seed_reports)}

class RepairedPredictor:
    def __init__(self,model,train,spec,kind='pava',predict_proba=False,k=50,n_grid=21,lo=.05,hi=.95):
        if kind not in ('pava','sort'): raise ValueError("kind must be 'pava' or 'sort'")
        if any(int(v)!=v or int(v) not in (-1,1) for v in dict(spec).values()): raise ValueError('directions must be +1 or -1')
        self.model=model; self.train=np.asarray(train,float); self.spec=spec; self.kind=kind; self.predict_proba=predict_proba; self.k=k; self.n_grid=n_grid; self.lo=lo; self.hi=hi
    def predict(self,data):
        X=np.asarray(data,float); names=list(data.columns) if hasattr(data,'columns') else [str(i) for i in range(X.shape[1])]
        fn=_predictor(self.model,self.predict_proba); out=fn(data)
        for key,sign in self.spec.items():
            col=names.index(key) if isinstance(key,str) else int(key); grid=_grid(self.train,X,col,self.k,self.n_grid,self.lo,self.hi)
            big=np.repeat(X,grid.shape[1],axis=0); big[:,col]=grid.ravel(); big_input=pd.DataFrame(big,columns=names) if hasattr(data,'columns') else big; f=fn(big_input).reshape(grid.shape)
            if self.kind=='pava': fixed=np.vstack([_pava(row,sign>0) for row in f])
            else:
                fixed=np.sort(f,axis=1)
                if sign<0: fixed=fixed[:,::-1]
            # Preserve the paper's own-value node read-off via sorted-grid first match.
            idx=np.where(np.isnan(X[:,col,None]),~np.isnan(grid),grid<X[:,col,None]).sum(1)
            out=out+(fixed[np.arange(len(X)),idx]-fn(data))
        return np.clip(out,0,1) if self.predict_proba else out
    def __call__(self,data): return self.predict(data)

def repair(model, data, spec, *, kind='pava', predict_proba=False, **kwargs):
    return RepairedPredictor(model,data,spec,kind,predict_proba,**kwargs)




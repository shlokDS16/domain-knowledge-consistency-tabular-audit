import sys, pickle, subprocess, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from monoaudit.api import _vpr, _pava, audit
ROOT=Path(__file__).resolve().parents[3]

def test_golden_curve_matches_original():
    sys.path.insert(0,str(ROOT/'analysis'/'revamp'/'main'))
    from endpoints import curve_vpr
    z=np.load(Path(__file__).parent/'data'/'1050__s0__tfm_grid.curves.npz')
    x=z['A1__CYCLOMATIC_COMPLEXITY__f0__x']; f=z['A1__CYCLOMATIC_COMPLEXITY__f0__f']
    assert abs(_vpr(x,f,1)['vpr']-curve_vpr(x,f,1)['vpr'])<=1e-12

def test_monotone_and_antimonotone():
    X=pd.DataFrame({'x':np.linspace(0,1,100)})
    class M:
        def __init__(self,s): self.s=s
        def predict(self,x): return self.s*x.x.to_numpy()
    assert audit(M(1),X,{'x':1}).features['x']['vpr']==0
    assert audit(M(-1),X,{'x':1}).features['x']['vpr']==1

def test_repairs_remove_probe_curve_violations():
    x=np.tile(np.linspace(0,1,22),(8,1)); f=np.tile(np.sin(np.linspace(0,18,22)),(8,1))
    for repaired in (np.vstack([_pava(row,True) for row in f]),np.sort(f,axis=1)):
        assert _vpr(x,repaired,1)['vpr']==0

def test_cli_smoke():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.datasets import make_regression
    with tempfile.TemporaryDirectory(dir=Path(__file__).parents[1]) as td:
        t=Path(td); X,y=make_regression(n_samples=90,n_features=2,random_state=2)
        frame=pd.DataFrame(X,columns=['x','z']); model=HistGradientBoostingRegressor(max_iter=3).fit(frame,y)
        mp=t/'m.pkl'; mp.write_bytes(pickle.dumps(model)); dp=t/'d.csv'; frame.to_csv(dp,index=False)
        sp=t/'s.yaml'; sp.write_text('x: 1\n'); out=t/'r.md'
        subprocess.run([sys.executable,'-m','monoaudit','audit','--model',str(mp),'--data',str(dp),'--spec',str(sp),'--out',str(out)],cwd=Path(__file__).parents[1],check=True)
        assert 'Monotonicity audit' in out.read_text()

from monoaudit import aggregate_reports

def test_fold_seed_aggregation():
    class M:
        def predict(self,x): return x.x.to_numpy()
    X=pd.DataFrame({'x':np.linspace(0,1,30)})
    r=audit(M(),X,{'x':1})
    out=aggregate_reports({0:[r,r],1:[r]})
    assert out['median_feature_vpr']==0 and out['n_seeds']==2

# S33 additions (review TOOL_REVIEW_CODEX_S33.md F2, F4)
import pytest
from monoaudit import repair
from monoaudit.api import Report

def test_decreasing_direction_and_ties():
    x=np.array([[0.,0.,1.,2.]]); f=np.array([[5.,9.,4.,3.]])
    r=_vpr(x,f,-1,min_pairs=1)  # first output kept at the tied value: 5,4,3 is non-increasing
    assert r['pairs']==2 and r['viol_pairs']==0
    assert _vpr(x,f,1,min_pairs=1)['viol_pairs']==2

def test_flat_row_exclusion_with_jitter_floor():
    x=np.tile(np.linspace(0,1,22),(2,1)); f=np.vstack([1e-9*np.sin(np.arange(22)),np.sin(np.arange(22))])
    assert _vpr(x,f,1)['n_excl']==0
    r=_vpr(x,f,1,floor=1e-6)
    assert r['n_excl']==1 and r['n_incl']==1 and r['pairs']==21

def _rep(viol,pairs):
    return Report({'x':{'direction':1,'viol_pairs':viol,'pairs':pairs,'vpr':viol/pairs}},{},{})

def test_aggregation_pools_folds_then_averages_seeds():
    out=aggregate_reports({0:[_rep(1,10),_rep(0,30)],1:[_rep(2,20)]})
    assert abs(out['features']['x']['mean_seed_vpr']-0.0625)<1e-12  # (1/40 + 2/20)/2; fold-mean 0.075, all-pooled 0.05
    assert abs(out['median_feature_vpr']-0.0625)<1e-12

class _Wavy:
    def predict(self,d): return np.sin(9*d.x.to_numpy())+.1*d.z.to_numpy()

def _frame():
    rng=np.random.default_rng(3); return pd.DataFrame({'x':rng.uniform(0,1,60),'z':rng.normal(size=60)})

@pytest.mark.parametrize('sign',[1,-1])
def test_sort_repair_is_monotone_off_grid(sign):
    X=_frame(); M=_Wavy()
    assert audit(M,X.iloc[:20],{'x':sign},train=X).features['x']['vpr']>0
    fixed=repair(M,X,{'x':sign},kind='sort')
    assert audit(fixed,X.iloc[:20],{'x':sign},train=X).features['x']['vpr']==0

@pytest.mark.parametrize('sign',[1,-1])
def test_pava_repair_reads_own_value_of_row_grid(sign):
    # Paper's A2: isotonic fit on each row's 21-node grid plus its own value, read at the own value. This is monotone on the
    # row's grid (test_repairs_remove_probe_curve_violations) but not necessarily when queried off-grid (README, Scope).
    from monoaudit.api import _grid
    X=_frame(); M=_Wavy(); probe=X.iloc[:20]
    got=repair(M,X,{'x':sign},kind='pava').predict(probe)
    G=_grid(np.asarray(X,float),np.asarray(probe,float),0)
    for i in range(len(probe)):
        rows=pd.DataFrame(np.repeat(probe.iloc[[i]].to_numpy(),G.shape[1],axis=0),columns=probe.columns); rows['x']=G[i]
        fit=_pava(M.predict(rows),sign>0)
        assert np.all(np.diff(fit)*sign>=-1e-12)
        idx=int((G[i]<probe.x.iloc[i]).sum())
        assert abs(got[i]-fit[idx])<1e-12

def test_repair_rejects_bad_direction():
    with pytest.raises(ValueError): repair(lambda d: d.x.to_numpy(),pd.DataFrame({'x':[0.,1.]}),{'x':2})

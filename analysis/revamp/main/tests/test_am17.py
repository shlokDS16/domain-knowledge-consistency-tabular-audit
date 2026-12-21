import numpy as np
import pandas as pd
import pytest
import analyze_am17 as A

def synthetic(tables=A.TABLES):
    rows=[]
    for i,t in enumerate(tables):
        for arm in ('A1',)+A.ARMS:
            for f in ('f1',):
                for s in A.SEEDS:
                    rows.append(dict(table=t,seed=s,arm=arm,feature=f,metric='vpr',value=.1 if arm in ('A13','A1') else .02))
            for s in A.SEEDS:
                rows.append(dict(table=t,seed=s,arm=arm,feature='',metric='loss',value=1. if arm=='A13' else 1.1))
    return pd.DataFrame(rows)

def reference(df): return A._vpr(df,'A1')[0]

def test_fixed_fourteen_tables_and_no_run_classification():
    assert len(A.TABLES)==14 and A.TABLES[-4:]==A.RERUN
    df=synthetic(); df=df[~((df.table=='196') & (df.arm=='A13'))]
    vals,_=A._vpr(df,'A13')
    assert '196' not in vals
    result=A.analyze(synthetic(),{},reference(synthetic()),{'per_table':{'A13':{t:.1 for t in A.OLD}}},not_run=A.RERUN)
    assert len(result['not_run'])==4 and all(x['reason']=='not run (cost)' for x in result['not_run'])

def test_checks_a_b_reject_bad_rows_and_reference():
    df=synthetic(); assert A.self_checks(df,{'1050':.1})['a']['passed'] is False
    assert A.self_checks(df,{'1050':.1})['b']['passed'] is True
    df=df[~((df.table=='1050')&(df.arm=='A13')&(df.seed==2))]
    assert A.self_checks(df,{'1050':.1})['b']['passed'] is False

@pytest.mark.parametrize('check', ['c','d','e'])
def test_checks_cde_failure(monkeypatch,check):
    if check=='c':
        monkeypatch.setattr(A,'ROOT',__import__('pathlib').Path('/missing'))
        with pytest.raises(FileNotFoundError): A.checks_c_d({})
    elif check=='d':
        assert 'd' in A.checks_c_d({},[]) # missing inputs are represented by failures
        monkeypatch.setattr(A.subprocess,'run',lambda *a,**k:type('P',(),{'returncode':1,'stdout':'','stderr':'mismatch'})())
        assert A.checks_c_d({},[])['d']['freeze_verify']['passed'] is False
    else:
        df=synthetic(); am16={'per_table':{'A13':{t:0. for t in A.OLD}}}
        with pytest.raises(ValueError): A.analyze(df,{},dict(A1=.1),am16)

@pytest.mark.parametrize('k,n,band',[(8,10,'also exceeds'),(7,10,'varies by model'),(5,10,'varies by model'),(4,10,'only'),(9,11,'also exceeds'),(7,11,'varies by model'),(5,11,'only')])
def test_g1_integer_band_edges(k,n,band):
    assert band in A.readings(k,n)
    if n<14: assert 'evaluable of the 14' in A.readings(k,n)

def test_g2_ties_and_n2():
    assert A.sign_counts([1e-12,-1e-12,2e-12,-3e-12])=={'above':1,'below':1,'ties':2,'n':4}

def test_g5_crossing_names_tables():
    df=synthetic(); pre=synthetic()
    pre.loc[(pre.table=='196')&(pre.arm=='A13')&(pre.metric=='vpr'),'value']=.01
    am16={'per_table':{'A13':{t:.1 for t in A.OLD}}}
    out=A.analyze(df,{},reference(df),am16,pre)
    assert '196' in out['G5']['crossings'] and '196' in out['G5']['sentence']

def test_nan_loss_only_excludes_g4():
    df=synthetic(); df.loc[(df.table=='1050')&(df.arm=='A13r_pava')&(df.metric=='loss'),'value']=np.nan
    out=A.analyze(df,{},reference(df),{'per_table':{'A13':{t:.1 for t in A.OLD}}})
    assert '1050' in out['estimands']['G1']['per_table']
    assert '1050' in out['estimands']['G3']['A13r_pava']['per_table']
    assert '1050' in out['estimands']['G4']['A13r_pava']['excluded_nan_loss']


def test_check_c_normalises_paths_and_fails_on_missing():
    import analyze_am17 as A
    assert A.norm_keys({r"runs\C02-main\results\x.json": "h"}) == {"runs/C02-main/results/x.json": "h"}
    out = A.checks_c_d({}, [])
    assert out["c"]["passed"] is False  # absent inputs must never pass vacuously

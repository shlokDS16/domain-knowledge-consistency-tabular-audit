import argparse, json, pickle
from pathlib import Path
import pandas as pd
import yaml
from .api import audit

def main():
 p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True); a=sub.add_parser('audit')
 a.add_argument('--model',required=True); a.add_argument('--data',required=True); a.add_argument('--spec',required=True); a.add_argument('--out',required=True); a.add_argument('--predict-proba',action='store_true')
 ns=p.parse_args(); model=pickle.loads(Path(ns.model).read_bytes()); data=pd.read_csv(ns.data)
 spec=yaml.safe_load(Path(ns.spec).read_text(encoding='utf-8'))
 report=audit(model,data,spec,predict_proba=ns.predict_proba)
 Path(ns.out).write_text(report.to_markdown(),encoding='utf-8')
if __name__=='__main__': main()

import pandas as pd, numpy as np, json
from scipy.stats import spearmanr
D="runs/P2-pilot-C02/main"
f=pd.read_csv(f"{D}/fold_rows.csv"); c=pd.read_csv(f"{D}/cases.csv")
r=f[f.sign_case=="right"].drop_duplicates(["table","seed","fold"])
t=r.groupby("table")[["loss_tabpfn","loss_lgb","loss_linear","loss_trivial"]].mean()
t["tabpfn_vs_lgb_rel"]=(t.loss_tabpfn-t.loss_lgb)/t.loss_lgb
t["lgb_vs_linear_rel"]=(t.loss_lgb-t.loss_linear)/t.loss_linear
t["lin_vs_trivial_rel"]=(t.loss_linear-t.loss_trivial)/t.loss_trivial
t.to_csv(f"{D}/baseline_parity.csv")
print(t.round(4).to_string())
rc=c[c.sign_case=="right"].groupby(["table","feature","source"]).agg(V=("trust_V","mean"),dL=("dL_proj_tabpfn","mean")).reset_index()
out={}
out["spearman_V_vs_cost_right_all"]=float(spearmanr(rc.V,rc.dL)[0]); out["n_tablefeature"]=int(len(rc))
d=rc[rc.source=="documented"]; out["spearman_V_vs_cost_right_documented"]=float(spearmanr(d.V,d.dL)[0]); out["n_doc"]=int(len(d))
out["cases_V_lt_0.5_but_cost_gt_5pct"]=rc[(rc.V<0.5)&(rc.dL>0.05)][["table","feature","V","dL"]].round(3).to_dict("records")
# violation split per learner overall (right-sign cases, table-level mean)
v=c[c.sign_case=="right"].groupby("table")[["viol_pair_tabpfn","viol_pair_lgb","viol_pair_linear"]].mean(); v.to_csv(f"{D}/viol_by_learner.csv"); print(v.round(3))
# tabpfn violation vs lgb unconstrained, count of tables tabpfn>lgb
out["tables_tabpfn_viol_gt_lgb"]=int((v.viol_pair_tabpfn>v.viol_pair_lgb).sum())
# H1-like: tabpfn pair violation >10% by table
out["tables_tabpfn_pair_viol_gt_10pct"]=int((v.viol_pair_tabpfn>0.10).sum())
json.dump(out,open(f"{D}/checks.json","w"),indent=1); print(json.dumps(out,indent=1))

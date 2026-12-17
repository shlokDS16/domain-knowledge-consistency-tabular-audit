"""Aggregate C02 pilot results -> runs/P2-pilot-C02/main/{cases.csv,table_summary.csv,summary.json}"""
import glob, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

D = "runs/P2-pilot-C02/main"
rows, meta = [], []
for f in sorted(glob.glob(f"{D}/res_*.json") + glob.glob("runs/P2-pilot-C02/lite_s12/res_*.json")):
    j = json.load(open(f))
    rows += j["rows"]
    meta.append(dict(table=j["table"], seed=j["seed"], n_work=j["n_work"], n_expert=j["n_expert"], wall_s=j["wall_s"],
                     n_dup=j["meta"]["n_dup"], dropped=";".join(j["meta"]["dropped"]), features=";".join(j["features"]),
                     truth=json.dumps(j["truth"]), source=json.dumps(j["source"]), pseudo_rho=json.dumps(j["pseudo_rho"])))
df = pd.DataFrame(rows)
pd.DataFrame(meta).to_csv(f"{D}/meta.csv", index=False)
df.to_csv(f"{D}/fold_rows.csv", index=False)
rel = lambda a, b: (a - b) / b
# case level = (table, feature, seed, sign_case); aggregate over folds
g = df.groupby(["table", "task", "feature", "source", "truth_sign", "sign_case", "seed"])
agg = g.agg(
    viol_pair_tabpfn=("viol_pair_tabpfn", "mean"), viol_row_tabpfn=("viol_row_tabpfn", "mean"),
    viol_pair_tabpfn_t3=("viol_pair_tol1e-3_tabpfn", "mean"), viol_row_tabpfn_t3=("viol_row_tol1e-3_tabpfn", "mean"),
    viol_pair_lgb=("viol_pair_lgb", "mean"), viol_pair_linear=("viol_pair_linear", "mean"), viol_pair_lgbmono=("viol_pair_lgb_mono", "mean"),
    viol_after_tabpfn=("viol_after_tabpfn", "mean"), viol_after_lgb=("viol_after_lgb", "mean"),
    mass_tabpfn=("mass_tabpfn", "sum"), tv_tabpfn=("tv_tabpfn", "sum"),
    L_tabpfn=("loss_tabpfn", "mean"), L_proj_tabpfn=("loss_proj_tabpfn", "mean"),
    L_lgb=("loss_lgb", "mean"), L_proj_lgb=("loss_proj_lgb", "mean"), L_lgbmono=("loss_lgb_mono", "mean"),
    L_linear=("loss_linear", "mean"), L_trivial=("loss_trivial", "mean"),
    t_proj=("t_proj_tabpfn", "sum"), t_probe=("t_tabpfn_probe", "sum"), t_base=("t_tabpfn_base_predict", "sum"),
).reset_index()
agg["trust_V"] = agg.mass_tabpfn / agg.tv_tabpfn.replace(0, np.nan)
agg["dL_proj_tabpfn"] = rel(agg.L_proj_tabpfn, agg.L_tabpfn)
agg["dL_proj_lgb"] = rel(agg.L_proj_lgb, agg.L_lgb)
agg["dL_lgbmono_vs_lgb"] = rel(agg.L_lgbmono, agg.L_lgb)
agg["lgbmono_vs_projtabpfn"] = rel(agg.L_lgbmono, agg.L_proj_tabpfn)
agg.to_csv(f"{D}/cases.csv", index=False)

S = {}
right = agg[agg.sign_case == "right"]
wrong = agg[agg.sign_case == "wrong"]
# per table headroom (documented-truth right-sign cases, all features) -- TabPFN violation rate
def tab(sub, label):
    t = sub.groupby("table").agg(
        viol_pair_tabpfn=("viol_pair_tabpfn", "mean"), viol_row_tabpfn=("viol_row_tabpfn", "mean"),
        viol_pair_tabpfn_t3=("viol_pair_tabpfn_t3", "mean"), viol_row_tabpfn_t3=("viol_row_tabpfn_t3", "mean"),
        viol_pair_lgb=("viol_pair_lgb", "mean"), viol_pair_lgbmono=("viol_pair_lgbmono", "mean"),
        viol_after_tabpfn=("viol_after_tabpfn", "max"),
        dL_proj_tabpfn=("dL_proj_tabpfn", "mean"), dL_proj_lgb=("dL_proj_lgb", "mean"),
        dL_lgbmono_vs_projtabpfn=("lgbmono_vs_projtabpfn", "mean"), dL_lgbmono_vs_lgb=("dL_lgbmono_vs_lgb", "mean"),
        n_cases=("seed", "size")).reset_index()
    t["subset"] = label
    return t
doc = right[right.source == "documented"]
ts = pd.concat([tab(doc, "documented_right"), tab(right[right.source == "pseudo"], "pseudo_right")])
# wrong sign loss: constrained tabpfn via projection and lgbm native, relative to the unconstrained
wt = wrong.groupby(["table", "source"]).agg(
    wrong_dL_proj_tabpfn=("dL_proj_tabpfn", "mean"), wrong_dL_lgbmono=("dL_lgbmono_vs_lgb", "mean"),
    wrong_viol_tabpfn=("viol_pair_tabpfn", "mean")).reset_index()
ts.to_csv(f"{D}/table_summary.csv", index=False)
wt.to_csv(f"{D}/table_summary_wrong.csv", index=False)
# seed SD of right-sign loss change (documented), per table
sd = doc.groupby(["table", "feature", "seed"]).dL_proj_tabpfn.mean().groupby(["table", "feature"]).agg(["mean", "std"]).reset_index()
sd.to_csv(f"{D}/right_sign_seed_sd.csv", index=False)
# trust AUC over cases (table, feature, seed): label wrong=1, score trust_V
def auc_cases(sub):
    y = (sub.sign_case == "wrong").astype(int).values
    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, sub.trust_V.fillna(0.5).values))
S["trust_auc_all"] = auc_cases(agg); S["n_cases_all"] = int(len(agg))
S["trust_auc_documented"] = auc_cases(agg[agg.source == "documented"]); S["n_cases_documented"] = int((agg.source == "documented").sum())
S["trust_auc_pseudo"] = auc_cases(agg[agg.source == "pseudo"]); S["n_cases_pseudo"] = int((agg.source == "pseudo").sum())
# per (table,feature) mean V right vs wrong
S["trust_V_right_mean"] = float(right.trust_V.mean()); S["trust_V_wrong_mean"] = float(wrong.trust_V.mean())
# AUC at (table,feature) level (seeds averaged)
cf = agg.groupby(["table", "feature", "source", "sign_case"]).trust_V.mean().reset_index()
yy = (cf.sign_case == "wrong").astype(int).values
S["trust_auc_tablefeature_level"] = float(roc_auc_score(yy, cf.trust_V.fillna(.5).values)); S["n_tablefeature_cases"] = int(len(cf) // 2)
# headroom
dh = ts[ts.subset == "documented_right"].set_index("table")
S["headroom_tabpfn_pair5pct_tables"] = int((dh.viol_pair_tabpfn >= 0.05).sum()); S["headroom_tables_total"] = int(len(dh))
S["headroom_tabpfn_pair5pct_tables_tol1e-3"] = int((dh.viol_pair_tabpfn_t3 >= 0.05).sum())
# wrong-sign loss >= 1% (documented features, mean per table)
wd = wt[wt.source == "documented"].set_index("table")
S["wrong_loss_ge1pct_tables_projection"] = int((wd.wrong_dL_proj_tabpfn >= 0.01).sum())
S["wrong_loss_ge1pct_tables_lgbmono"] = int((wd.wrong_dL_lgbmono >= 0.01).sum())
S["right_sign_dL_within_sd_cases"] = None
m = sd.copy()
m["within"] = m["mean"].abs() <= m["std"].fillna(np.inf)
S["right_sign_dL_within_1sd_frac"] = float(m.within.mean()); S["right_sign_cases"] = int(len(m))
S["right_sign_dL_abs_le_0.5pct_frac"] = float((m["mean"].abs() <= 0.005).mean())
S["viol_after_projection_max"] = float(agg.viol_after_tabpfn.max())
S["viol_lgbmono_native_max"] = float(right.viol_pair_lgbmono.max())
S["lgbmono_not_worse_than_proj_tabpfn_tables"] = int((dh.dL_lgbmono_vs_projtabpfn <= 0.005).sum())
S["cost_ratio_projection_total_vs_base_predict"] = float((right.t_probe.sum() + right.t_proj.sum()) / right.t_base.sum())
S["cost_ratio_probe_vs_base_predict_per_case"] = float(right.t_probe.sum() / right.t_base.sum())
json.dump(S, open(f"{D}/summary.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(ts.round(4).to_string()); print(wt.round(4).to_string()); print(sd.round(4).to_string()); print(json.dumps(S, indent=1))

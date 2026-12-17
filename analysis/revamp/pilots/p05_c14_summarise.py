import os, json, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
OUT = os.path.join(os.getcwd(), "runs", "P2-pilot-C14")
NATIVE = {31, 37, 1067, 1487, 1489, 40983}
rows = []; par = []; info = []
for f in sorted(glob.glob(os.path.join(OUT, "table_*.json"))):
    d = json.load(open(f)); rows += d["rows"]
    par.append(dict(table=d["table"], **d["parity"], leak=d["leak_max_single_auc"], n_dup=d["info"]["n_dup_removed"], dropped=len(d["info"]["dropped"]), secs=d["secs"]))
R = pd.DataFrame(rows).drop(columns=["rk_log"]); R.to_csv(os.path.join(OUT, "per_run.csv"), index=False)
P = pd.DataFrame(par); P.to_csv(os.path.join(OUT, "parity.csv"), index=False)
num = [c for c in R.columns if c not in ("table", "seed", "scen") and R[c].dtype != object]
def agg(s):
    g = R[R.scen == s].groupby("table")[num].mean(); g["native"] = g.index.isin(NATIVE); return g
S1, S2, N = agg("S1"), agg("S2"), agg("N")
S1.to_csv(os.path.join(OUT, "table_means_S1.csv")); N.to_csv(os.path.join(OUT, "table_means_null.csv")); S2.to_csv(os.path.join(OUT, "table_means_S2.csv"))
sd = R[R.scen == "S1"].groupby("table")[["keep_agree", "redistil16_agree", "rk8_agree", "redistil16_churn", "r0_agree_old"]].std()
res = {}
def cnt(mask, sub=None):
    m = mask if sub is None else mask[sub]
    return int(m.sum()), int(len(m))
nat = S1.native.values
drop = S1.r0_agree_old - S1.keep_agree
res["drop_pts_S1"] = (100 * drop).round(2).to_dict()
res["churn16_S1"] = S1.redistil16_churn.round(3).to_dict(); res["churn16_null"] = N.redistil16_churn.round(3).to_dict()
res["churn8_S1"] = S1.redistil16_churn8.round(3).to_dict()
res["flip_test_S1"] = S1.flip_test.round(4).to_dict(); res["flip_test_null"] = N.flip_test.round(4).to_dict()
res["kill_i_churn_lt20"] = cnt(S1.redistil16_churn < 0.20); res["kill_i_native"] = cnt(S1.redistil16_churn < 0.20, nat)
res["kill_ii_drop_lt1"] = cnt(drop < 0.01); res["kill_ii_native"] = cnt(drop < 0.01, nat)
gap = S1.redistil16_agree - S1.rk8_agree
res["kill_iii_rk8_gt1pt_below"] = cnt(gap > 0.01); res["kill_iii_native"] = cnt(gap > 0.01, nat)
res["drop_ge2_tables"] = cnt(drop >= 0.02); res["drop_ge2_native"] = cnt(drop >= 0.02, nat)
res["rk8_minus_redistil16_pts"] = (-100 * gap).round(2).to_dict()
best_cheap = S1[["thronly_agree", "relabel_agree"]].max(1)
res["rk8_minus_bestcheap_pts"] = (100 * (S1.rk8_agree - best_cheap)).round(2).to_dict()
res["rk8_beats_cheap_by_ge0.5pt"] = cnt((S1.rk8_agree - best_cheap) >= 0.005); res["rk8_beats_cheap_native"] = cnt((S1.rk8_agree - best_cheap) >= 0.005, nat)
res["rk8_minus_redistil24_pts"] = (100 * (S1.rk8_agree - S1.redistil24_agree)).round(2).to_dict()
res["redistil24_beats_rk8_by_gt1"] = cnt((S1.redistil24_agree - S1.rk8_agree) > 0.01)
res["mean_agree_S1"] = {a: round(float(S1[a + "_agree"].mean()) * 100, 2) for a in ["keep", "redistil16", "redistil24", "thronly", "relabel", "rk2", "rk4", "rk8", "rk16", "sirus", "sirus_keep"]}
res["redistil16_edits_S1"] = S1.redistil16_edits.round(2).to_dict(); res["rk_k_to_within1_S1"] = S1.rk_k_to_within1.round(2).to_dict()
res["edit_ratio_rk8_over_redistil16"] = (S1.rk8_edits / S1.redistil16_edits.replace(0, np.nan)).round(2).to_dict()
w = R[R.scen == "S1"].groupby("table")
res["mean_churn_S1"] = float(S1.redistil16_churn.mean()); res["mean_churn_null"] = float(N.redistil16_churn.mean())
res["mean_churn_thronly_S1"] = float(S1.thronly_churn.mean()); res["sirus_churn_S1"] = S1.sirus_churn.round(3).to_dict(); res["sirus_churn_null"] = N.sirus_churn.round(3).to_dict()
res["agree_drop_null_pts"] = (100 * (N.r0_agree_old - N.keep_agree)).round(2).to_dict()
try:
    res["wilcoxon_churn_S1_vs_null_p"] = float(wilcoxon(S1.redistil16_churn, N.redistil16_churn).pvalue)
    res["wilcoxon_rk8_vs_redistil16_p"] = float(wilcoxon(S1.rk8_agree, S1.redistil16_agree).pvalue)
    res["wilcoxon_rk8_vs_bestcheap_p"] = float(wilcoxon(S1.rk8_agree, best_cheap).pvalue)
except Exception as e: res["wilcoxon_err"] = str(e)
res["seed_sd_S1_pts"] = {c: (100 * sd[c].mean()).round(2) for c in sd.columns}
json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float)); print(P.round(3).to_string())

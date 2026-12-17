"""Aggregate runs/P2-pilot-C03/<tag>/t*_r*.json into tables and the frozen GO/KILL/REDESIGN rule (R-D08 OI-020).
Usage: py -3.14 analysis/revamp/pilots/p06_c03_aggregate.py [--tag main]
"""
import glob, json, sys, os
import numpy as np, pandas as pd

tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "main"
d = f"runs/P2-pilot-C03/{tag}"
rows = []
for f in sorted(glob.glob(f"{d}/t*_r*.json")):
    j = json.load(open(f))
    rec = dict(table=j["table"], r=j["r"], m=j["m_chosen"], mc=j["m_chosen_corrupt"], time_s=j["time_s"], b3_w=j["b3_w"],
               n_leaves=j["n_leaves"], n_flip=len(j["flipped"]))
    for a, v in j["arms"].items():
        rec[f"ll_{a}"] = v["ll"]; rec[f"auc_{a}"] = v["auc"]
    rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv(f"{d}/all_results.csv", index=False)
arms = ["A1_m10", "A1_m20", "A1_m40", "A1g", "B1", "B2", "B3", "B4", "B5_lr", "B5_lgb", "C1g", "C1_m10", "C1_m20", "C1_m40",
        "B4_m10", "B4_m20", "B4_m40", "TRIV", "ORACLE_LABEL"]
for a in arms:
    df[f"rel_{a}"] = (df[f"ll_{a}"] - df["ll_A0"]) / df["ll_A0"]
    df[f"dauc_{a}"] = df[f"auc_{a}"] - df["auc_A0"]
tabs = sorted(df.table.unique())
med = df.groupby("table")[[f"rel_{a}" for a in arms]].median()
sd = df.groupby("table")[[f"rel_{a}" for a in arms]].std(ddof=1)
nres = df.groupby("table").size()
med.columns = arms; sd.columns = arms
medauc = df.groupby("table")[[f"dauc_{a}" for a in arms]].median(); medauc.columns = arms
base = df.groupby("table")[["ll_A0", "auc_A0", "ll_TRIV", "ll_B5_lr", "ll_B5_lgb", "ll_B2", "ll_ORACLE_LABEL", "auc_B2", "auc_B5_lr", "auc_B5_lgb"]].median()
base["n_resamples"] = nres
base["m_chosen_median"] = df.groupby("table")["m"].median()
base["m_chosen_corrupt_median"] = df.groupby("table")["mc"].median()
med.to_csv(f"{d}/median_rel_logloss_vs_A0.csv"); sd.to_csv(f"{d}/sd_rel_logloss_vs_A0.csv")
medauc.to_csv(f"{d}/median_dauc_vs_A0.csv"); base.to_csv(f"{d}/table_baselines.csv")

# GO criteria
crit = {}
q1 = [t for t in tabs if med.loc[t, "A1g"] <= -0.02]
q1sd = [t for t in q1 if abs(med.loc[t, "A1g"]) > sd.loc[t, "A1g"]]
crit["i_tables_ge2pct"] = q1; crit["i_tables_ge2pct_and_gt_SD"] = q1sd
crit["i_pass"] = len(q1) >= 3 and len(q1sd) >= 3
# (ii) A1g vs better of B1,B3 (per row)
df["best_B1B3"] = df[["ll_B1", "ll_B3"]].min(axis=1)
df["rel_vs_best"] = (df["ll_A1g"] - df["best_B1B3"]) / df["best_B1B3"]
mt = df.groupby("table")["rel_vs_best"].median()
q2 = [t for t in tabs if mt[t] <= -0.01]
crit["ii_per_table_median_rel_vs_best_B1B3"] = mt.round(4).to_dict()
crit["ii_tables_beating_ge1pct"] = q2
crit["ii_pooled_median_rel"] = float(df["rel_vs_best"].median())
crit["ii_pass"] = len(q2) >= 3 and crit["ii_pooled_median_rel"] <= -0.01
# loses to B3
df["rel_vs_B3"] = (df["ll_A1g"] - df["ll_B3"]) / df["ll_B3"]
m3 = df.groupby("table")["rel_vs_B3"].median()
lose = [t for t in tabs if m3[t] > 0]
crit["A1g_vs_B3_median_rel"] = m3.round(4).to_dict(); crit["A1g_loses_to_B3_tables"] = lose
crit["kill_B3_clause"] = len(lose) >= 4
# (iii) corruption
q3 = [t for t in tabs if med.loc[t, "C1g"] <= 0.01]
crit["iii_tables_within_1pct"] = q3; crit["iii_C1g_median_rel"] = med["C1g"].round(4).to_dict()
crit["iii_pass"] = len(q3) >= 4
if crit["kill_B3_clause"] or not crit["i_pass"]:
    verdict = "KILL"
elif crit["i_pass"] and crit["ii_pass"] and crit["iii_pass"]:
    verdict = "GO"
elif crit["i_pass"] and crit["ii_pass"] and not crit["iii_pass"]:
    verdict = "REDESIGN"
else:
    verdict = "UNDEFINED(i pass, B3 clause clear, but (ii) fails): frozen rule gives no label"
crit["verdict_mechanical"] = verdict
crit["pooled_median_rel_A1g"] = float(df["rel_A1g"].median())
crit["pooled_median_rel_B3"] = float(df["rel_B3"].median()); crit["pooled_median_rel_B1"] = float(df["rel_B1"].median())
crit["time_total_s"] = float(df["time_s"].sum()); crit["time_mean_s"] = float(df["time_s"].mean()); crit["n_runs"] = int(len(df))
json.dump(crit, open(f"{d}/go_criteria.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print((med * 100).round(2).to_string()); print("SD (pct)"); print((sd[["A1g", "C1g", "B3"]] * 100).round(2).to_string())
print(base.round(4).to_string())
print(json.dumps(crit, indent=1, default=float))

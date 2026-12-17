"""Aggregate P2 pilot C01 per-(table,seed) files into CSV tables and summary.json. Run from project root."""
import os, json, glob
import numpy as np, pandas as pd

OUT = "runs/P2-pilot-C01"
rows = []
for fn in sorted(glob.glob(f"{OUT}/per_table_seed/t*_s*.json")):
    d = json.load(open(fn))
    for dn, o in d["deciders"].items():
        r = dict(table=d["table"], seed=d["seed"], decider=dn, n=d["n"], wall_s=d["wall_s"], acc_full=o["acc_full"], oracle=o["oracle_aurc"],
                 accT=d["acc"]["T"], accL=d["acc"]["L"], accX=d["acc"]["X"], accR=d["acc"]["R"],
                 aucT=d["auc"].get("T"), aucL=d["auc"].get("L"), aucX=d["auc"].get("X"), aucR=d["auc"].get("R"), shareT=d["decider_best_share_T"])
        for k, v in o["aurc"].items(): r["aurc_" + k] = v
        for k, v in o["acc80"].items(): r["acc80_" + k] = v
        for k, v in o["rho"].items(): r["rho_" + k] = v
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/seed_level.csv", index=False)
S = {}
tabs = sorted(df.table.unique())
per = []
for dn in ["best", "T", "L"]:
    for t in tabs:
        g = df[(df.table == t) & (df.decider == dn)]
        if g.empty: continue
        base = np.minimum(g.aurc_msp_dec, g.aurc_ent_dec)  # best single-model confidence (decider's own)
        dif_single = base - g.aurc_xfam                       # >0 means XFAM better
        dif_msp = g.aurc_msp_dec - g.aurc_xfam
        dif_sf = g.aurc_spread_sf - g.aurc_xfam
        dif_ens = g.aurc_ens_msp - g.aurc_xfam
        dif_minconf = g.aurc_minconf - g.aurc_xfam
        sd = lambda x: float(x.std(ddof=1)) if len(x) > 1 else float("nan")
        per.append(dict(decider=dn, table=t, n_seeds=len(g), n=int(g.n.iloc[0]), acc=g.acc_full.mean(), accT=g.accT.mean(), accL=g.accL.mean(), accX=g.accX.mean(), accR=g.accR.mean(),
                        aucT=g.aucT.mean(), aucL=g.aucL.mean(), aucX=g.aucX.mean(), aucR=g.aucR.mean(), majority_acc_err=1 - g.acc_full.mean(),
                        aurc_random=g.aurc_random.mean(), aurc_msp=g.aurc_msp_dec.mean(), aurc_ent=g.aurc_ent_dec.mean(), aurc_spread_sf=g.aurc_spread_sf.mean(),
                        aurc_D=g.aurc_D_tv.mean(), aurc_minconf=g.aurc_minconf.mean(), aurc_xfam=g.aurc_xfam.mean(), aurc_ens=g.aurc_ens_msp.mean(), aurc_oracle=g.oracle.mean(),
                        headroom=(g.aurc_msp_dec - g.oracle).mean(),
                        gain_vs_bestsingle=dif_single.mean(), gain_vs_bestsingle_sd=sd(dif_single), visible_single=bool(dif_single.mean() > 0 and dif_single.mean() > sd(dif_single)),
                        gain_vs_msp=dif_msp.mean(), gain_vs_sf=dif_sf.mean(), gain_vs_sf_sd=sd(dif_sf), visible_sf=bool(dif_sf.mean() > 0 and dif_sf.mean() > sd(dif_sf)),
                        gain_vs_ens=dif_ens.mean(), gain_vs_ens_sd=sd(dif_ens), gain_vs_minconf=dif_minconf.mean(),
                        acc80_msp=g.acc80_msp_dec.mean(), acc80_xfam=g.acc80_xfam.mean(), acc80_ens=g.acc80_ens_msp.mean(),
                        rho_xfam=g.rho_xfam.mean(), rho_D=g.rho_D_tv.mean(), rho_sf=g.rho_spread_sf.mean(), rho_msp=g.rho_msp_dec.mean(), rho_ens=g.rho_ens_msp.mean(),
                        wall_min_per_table_seed=g.wall_s.mean() / 60))
P = pd.DataFrame(per); P.to_csv(f"{OUT}/per_table.csv", index=False)
for dn in ["best", "T", "L"]:
    p = P[P.decider == dn]
    if p.empty: continue
    S[dn] = dict(tables=int(len(p)),
                 headroom_ge_0p02=int((p.headroom >= 0.02).sum()),
                 visible_vs_bestsingle=int(p.visible_single.sum()), xfam_lower_than_bestsingle_mean=int((p.gain_vs_bestsingle > 0).sum()),
                 visible_vs_samefamily=int(p.visible_sf.sum()), xfam_lower_than_samefamily_mean=int((p.gain_vs_sf > 0).sum()),
                 xfam_lower_than_ens_mean=int((p.gain_vs_ens > 0).sum()), xfam_lower_than_ens_ge_sd=int((p.gain_vs_ens > p.gain_vs_ens_sd).sum()),
                 ens_lower_than_msp=int((p.gain_vs_msp - p.gain_vs_ens < 0).sum()),
                 rho_xfam_ge_0p15=int((p.rho_xfam >= 0.15).sum()), rho_D_ge_0p15=int((p.rho_D >= 0.15).sum()), rho_sf_ge_0p15=int((p.rho_sf >= 0.15).sum()), rho_msp_ge_0p15=int((p.rho_msp >= 0.15).sum()),
                 mean_gain_vs_bestsingle=float(p.gain_vs_bestsingle.mean()), mean_gain_vs_sf=float(p.gain_vs_sf.mean()), mean_gain_vs_ens=float(p.gain_vs_ens.mean()),
                 mean_aurc=dict(msp=float(p.aurc_msp.mean()), ent=float(p.aurc_ent.mean()), sf=float(p.aurc_spread_sf.mean()), D=float(p.aurc_D.mean()), minconf=float(p.aurc_minconf.mean()),
                                xfam=float(p.aurc_xfam.mean()), ens=float(p.aurc_ens.mean()), oracle=float(p.aurc_oracle.mean()), random=float(p.aurc_random.mean())),
                 max_wall_min_per_table_seed=float(p.wall_min_per_table_seed.max()), total_wall_min_mean_over_seeds_sum_tables=float(p.wall_min_per_table_seed.sum()))
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(P[P.decider == "best"][["table", "n", "accT", "accL", "accR", "aucT", "aucL", "aucR", "headroom", "aurc_msp", "aurc_xfam", "aurc_sf" if False else "aurc_spread_sf", "aurc_ens", "gain_vs_bestsingle", "gain_vs_bestsingle_sd", "gain_vs_sf", "gain_vs_ens", "rho_xfam", "rho_sf", "rho_D"]].round(4).to_string())

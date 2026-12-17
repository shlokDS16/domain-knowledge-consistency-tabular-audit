"""Aggregate P04 per-table results into runs/P2-pilot-C09/summary_*.csv and verdict.json."""
import json, glob, numpy as np, pandas as pd
OUT = "runs/P2-pilot-C09"
rows, uc, meta = [], [], []
for fn in sorted(glob.glob(f"{OUT}/table_*.json")):
    r = json.load(open(fn)); d = pd.DataFrame(r["recs"]); t = r["table"]
    meta.append(dict(table=t, task=r["task"], wall=r["wall"], **{k: v for k, v in r["info"].items() if k != "noisy_cols"},
                     t_A=r["times"]["A"], t_B=r["times"]["B"], t_C=r["times"]["C"], t_D=r["times"]["D"], sd0_maxdiff=d.trav_sd0_maxdiff.max()))
    for c in r["unit_check"]:
        uc.append(dict(table=t, **c))
    # clean ceilings: mean over folds (one value per fold)
    cl = d.drop_duplicates("fold")
    for s, g in d.groupby("s"):
        m = g[["A", "B", "C", "D", "E", "F", "T"]].mean()
        Lc = cl.L_clean.mean(); gap = m.A - Lc
        sd_rep = g.groupby(["fold", "rep"])[["A", "D"]].mean()
        # per-(fold,rep) recovery -> SD over 9 resamples (3 folds x 3 noise reps)
        rec_i = (g.A - g.D) / (g.A - g.L_clean).replace(0, np.nan)
        rows.append(dict(table=t, task=r["task"], s=s, L_clean=Lc, L_clean_seed2=cl.L_clean_seed2.mean(), L_triv=cl.L_triv.mean(), L_lin_clean=cl.L_lin_clean.mean(),
                         L_tuned_clean=cl.L_tuned_clean.mean(), **m.to_dict(),
                         rel_gap_A=(m.A - Lc) / Lc, recov_D=(m.A - m.D) / gap if gap > 0 else np.nan, recov_B=(m.A - m.B) / gap if gap > 0 else np.nan,
                         recov_E=(m.A - m.E) / gap if gap > 0 else np.nan, recov_C=(m.A - m.C) / gap if gap > 0 else np.nan,
                         recov_D_sd_resamples=float(rec_i.std()),
                         D_vs_B_rel=(m.B - m.D) / m.B, D_vs_E_rel=(m.E - m.D) / m.E, D_vs_C_rel=(m.C - m.D) / m.C,
                         D_vs_minBE_rel=(min(m.B, m.E) - m.D) / min(m.B, m.E), D_vs_A_rel=(m.A - m.D) / m.A,
                         tuned_rel_gap=(m["T"] - cl.L_tuned_clean.mean()) / cl.L_tuned_clean.mean(),
                         parity_rel=abs(cl.L_clean.mean() - cl.L_clean_seed2.mean()) / cl.L_clean.mean()))
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/summary_per_table.csv", index=False)
pd.DataFrame(uc).to_csv(f"{OUT}/unit_check.csv", index=False); M = pd.DataFrame(meta); M.to_csv(f"{OUT}/table_meta_timing.csv", index=False)
v = {}
for s, g in S.groupby("s"):
    v[str(s)] = dict(n_tables=len(g), headroom_ge5pct=int((g.rel_gap_A >= 0.05).sum()), recov_D_ge30=int((g.recov_D >= 0.30).sum()),
                     kill_D_lt0p5_vs_both=int((g.D_vs_minBE_rel < 0.005).sum()), D_beats_both_by_0p5=int((g.D_vs_minBE_rel >= 0.005).sum()),
                     D_beats_C_by_0p5=int((g.D_vs_C_rel >= 0.005).sum()), D_beats_B_by_0p5=int((g.D_vs_B_rel >= 0.005).sum()), D_beats_E_by_0p5=int((g.D_vs_E_rel >= 0.005).sum()),
                     parity_max=float(g.parity_rel.max()), parity_ok_tables=int((g.parity_rel <= 0.05).sum()),
                     median_recov_D=float(g.recov_D.median()), median_recov_B=float(g.recov_B.median()), median_recov_E=float(g.recov_E.median()),
                     tuned_rel_gap_ge5=int((g.tuned_rel_gap >= 0.05).sum()))
M2 = M.copy(); M2["D_over_A_time"] = M2.t_D / M2.t_A; M2["B_over_A_time"] = M2.t_B / M2.t_A; M2.to_csv(f"{OUT}/table_meta_timing.csv", index=False)
v["time_D_over_A_median"] = float(M2.D_over_A_time.median()); v["time_D_over_A_max"] = float(M2.D_over_A_time.max())
v["unit_check_max_absdiff_D"] = float(pd.DataFrame(uc).maxabs_D.max()); v["unit_check_max_mc_se_D"] = float(pd.DataFrame(uc).max_mc_se_D.max())
v["unit_check_max_absdiff_C"] = float(pd.DataFrame(uc).maxabs_C.max()); v["unit_check_max_mc_se_C"] = float(pd.DataFrame(uc).max_mc_se_C.max())
v["sd0_traversal_maxdiff"] = float(M.sd0_maxdiff.max()); v["total_wall_s"] = float(M.wall.sum())
json.dump(v, open(f"{OUT}/verdict.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(S[["table", "s", "L_clean", "A", "B", "C", "D", "E", "F", "rel_gap_A", "recov_D", "recov_B", "recov_E", "D_vs_minBE_rel", "D_vs_C_rel"]].round(4).to_string())
print(json.dumps(v, indent=1))

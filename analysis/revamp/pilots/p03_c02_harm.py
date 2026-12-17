"""P03 phase A (exploratory, development tables only): does the C02 trust statistic V predict the HARM of imposing a
monotone constraint better than the Spearman-agreement (B1) and held-out-loss (B2) baselines?

Reads only the P01 cache (no model is fitted). Plan and GO rule: research/revamp/decisions/R-D08_topic.md "Round-2 plan".
Run: python -I analysis/revamp/pilots/p03_c02_harm.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
SRC = [ROOT / "runs/P2-pilot-C02/main/fold_rows.csv", ROOT / "runs/P2-pilot-C02/lite_s12/fold_rows.csv"]
OUT = ROOT / "runs/P2-pilot-P03"
OUT.mkdir(parents=True, exist_ok=True)


def load():
    frames = []
    for p in SRC:
        if p.exists():
            frames.append(pd.read_csv(p))
    d = pd.concat(frames, ignore_index=True)
    d = d.drop_duplicates(subset=["table", "seed", "fold", "feature", "sign_case"])
    return d


def main():
    d = load()
    d["h"] = (d["loss_proj_tabpfn"] - d["loss_tabpfn"]) / d["loss_tabpfn"]
    # oriented so that higher = more expected harm
    d["B1"] = d["claimed_sign"] * d["pseudo_rho"] * -1.0
    d["T1"] = d["mass_tabpfn"] / d["tv_tabpfn"].replace(0, np.nan)
    key = ["table", "seed", "feature", "sign_case"]
    g = d.groupby(key)["h"]
    s, c = g.transform("sum"), g.transform("count")
    d["B2"] = np.where(c > 1, (s - d["h"]) / (c - 1).clip(lower=1), np.nan)
    d = d.dropna(subset=["h", "B1", "B2", "T1"])

    def rho(x, y):
        if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
            return np.nan
        return float(spearmanr(x, y).correlation)

    res = {"n_units": int(len(d)), "sources": [str(p.relative_to(ROOT)) for p in SRC if p.exists()]}
    for scope, sub in [("all", d), ("right_sign", d[d.sign_case == "right"]), ("documented", d[d.source == "documented"]),
                       ("documented_right", d[(d.source == "documented") & (d.sign_case == "right")])]:
        res[scope] = {k: rho(sub[k], sub["h"]) for k in ["B1", "B2", "T1"]} | {"n": int(len(sub))}
    per = []
    for t, sub in d.groupby("table"):
        r = {"table": int(t), "n": int(len(sub))} | {k: rho(sub[k], sub["h"]) for k in ["B1", "B2", "T1"]}
        r["T1_beats_both_by_0.10"] = bool(r["T1"] >= max(r["B1"], r["B2"]) + 0.10) if not np.isnan(r["T1"]) else False
        per.append(r)
    per = pd.DataFrame(per)
    per.to_csv(OUT / "per_table.csv", index=False)
    a = res["all"]
    pooled_go = a["T1"] >= max(a["B1"], a["B2"]) + 0.10
    n_tab = int(per["T1_beats_both_by_0.10"].sum())
    res["per_table_T1_wins"] = n_tab
    res["GO_trust_angle"] = bool(pooled_go and n_tab >= 4)
    # decision-rule view: does B2 > 0 (CV says the constraint costs loss) flag harmful cases (h > 1 %)?
    harm = d["h"] > 0.01
    flag = d["B2"] > 0.0
    res["B2_rule"] = {"harmful_units": int(harm.sum()), "flagged": int(flag.sum()),
                      "recall": float((harm & flag).sum() / max(harm.sum(), 1)),
                      "precision": float((harm & flag).sum() / max(flag.sum(), 1))}
    d.to_csv(OUT / "units.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(per.to_string(index=False))


if __name__ == "__main__":
    main()

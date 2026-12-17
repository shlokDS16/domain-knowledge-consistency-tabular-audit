"""Effect visibility: mean paired differences vs SD over 9 resamples (3 folds x 3 noise draws). Writes runs/P2-pilot-C09/visibility.csv"""
import json, glob, pandas as pd
rows = []
for fn in sorted(glob.glob("runs/P2-pilot-C09/table_*.json")):
    r = json.load(open(fn)); d = pd.DataFrame(r["recs"])
    for s, g in d.groupby("s"):
        for a, b in [("A", "L_clean"), ("A", "D"), ("B", "D"), ("E", "D"), ("C", "D")]:
            x = g[a] - g[b]
            rows.append(dict(table=r["table"], s=s, pair=f"{a}-{b}", mean=x.mean(), sd=x.std(), n=len(x), mean_over_sd=x.mean() / x.std()))
V = pd.DataFrame(rows); V.to_csv("runs/P2-pilot-C09/visibility.csv", index=False)
for (s, pair), g in V.groupby(["s", "pair"]):
    print(s, pair, "tables with |mean|>sd:", int((g["mean"].abs() > g.sd).sum()), "of", len(g), "; D better (mean>0):", int((g["mean"] > 0).sum()))

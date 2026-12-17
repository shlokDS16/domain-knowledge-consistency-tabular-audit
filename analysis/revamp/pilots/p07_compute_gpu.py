"""P07 K4 recompute with the GT1 GPU timings (PRP4-S12, 2026-11-18; OI-029 "GPU plus small cuts").

Inputs (all measured): runs/P2-pilot-C02-P07/timing.csv (CPU, 6 threads, K3-C3 cycle-2 harness) and
runs/P2-pilot-C02-P07-gpu/raw/*_{tfm_grid,a13}_f0.json (GT1, RTX 5070 Ti Laptop). Output: runs/P2-pilot-C02-P07/compute_plan.json.
Structure follows plan s6 and p07_kchecks.k4 (G units per table-seed); table counts follow SIGN-C02 (14 tier-A tables, 31 main
tables with the exceptions). Planning figures, not results.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

R = "runs/P2-pilot-C02-P07"
T = pd.read_csv(f"{R}/timing.csv")
gpu = {}
for kind in ("tfm_grid", "a13"):
    for f in glob.glob(f"{R}-gpu/raw/*_{kind}_f0.json"):
        d = json.load(open(f))
        key = "s_per_G" if kind == "tfm_grid" else "s_per_G_ne8"
        gpu.setdefault(kind, {})[os.path.basename(f).split("_")[0]] = float(np.mean([x[key] for x in d["features"]]))
sG_gpu = float(np.mean(list(gpu["tfm_grid"].values())))
sG13_gpu = float(np.mean(list(gpu["a13"].values())))
a1 = T[(T.item == "tfm_grid") & (T.arm == "A1+A2")]
sG_cpu = float(a1.groupby("table").s_per_G.mean().mean())
ratio = float(T[(T.item == "tfm_grid") & (T.arm == "A15a")].groupby("table").ratio_vs_A2.mean().mean())

N_A, SEEDS_A, N_TOTAL = 14, 3, 31
N_B = N_TOTAL - N_A
FOLDS = 5
scale8 = 6 / 8  # CPU timings were taken at 6 threads; the main study runs at 8


def tfm_hours(sG, GA, GB, b_tables=True):
    return (N_A * SEEDS_A * GA + (N_B * GB if b_tables else 0)) * sG * 1.15 / 3600


GA_full = 15 + 15 * ratio + 9.7 + 3 + 27  # base + A15a + 41-point audit grid + joint checks + inner-CV admission check
GA_cut = 15 + 15 * ratio + 3              # small cuts: audit grid at seed 0 on 5 tables only (below), admission check dropped
GB = 15 + 15 * ratio
audit_extra = 5 * 29 * sG_gpu * 1.15 / 3600  # 41-point audit grid kept on 5 tier-A tables at seed 0 (sensitivity (iv))

fa = T[T.item == "fact"]
fold_total = float(fa.groupby(["table", "fold"]).wall_s.sum().mean())
lab = float(fa[fa.arm == "tabpfn_label"].groupby(["table", "fold"]).wall_s.sum().mean())
fact_cpu_rest = fold_total - lab
fact_lab_gpu = lab * sG_gpu / (sG_cpu)  # same forward-pass structure as the grid
dist_folds = N_A * SEEDS_A * FOLDS
gb = T[(T.item.isin(["gbdt_k3", "native3"])) & T.what.str.contains("search", na=False)]
gbdt_h = float(gb.groupby("table").wall_s.sum().mean()) * N_TOTAL * FOLDS * scale8 / 3600
deep = T[T.item == "deep"]
a18_h = float(deep[deep.arm == "A18"].wall_s.mean()) * 16 * N_A * FOLDS * scale8 / 3600
a11a_h = float(deep[deep.arm == "A11a"].wall_s.mean()) * 16 * N_A * FOLDS * scale8 / 3600

plans = {}
for name, GA, tabicl_b in (("as_planned_on_gpu", GA_full, True), ("small_cuts_on_gpu", GA_cut, False)):
    tp = tfm_hours(sG_gpu, GA, GB) + (audit_extra if name == "small_cuts_on_gpu" else 0)
    ti = tfm_hours(sG13_gpu, GA, GB, b_tables=tabicl_b)
    g = {"gpu_tabpfn_repairs_h": tp, "gpu_tabicl_h": ti, "gpu_distillation_labelling_h": fact_lab_gpu * dist_folds / 3600,
         "cpu_gbdt_cv_search_h": gbdt_h, "cpu_distillation_students_h": fact_cpu_rest * dist_folds * scale8 / 3600,
         "cpu_realmlp_A18_h": a18_h, "cpu_lipschitz_A11a_h": a11a_h}
    g["gpu_total_h"] = g["gpu_tabpfn_repairs_h"] + g["gpu_tabicl_h"] + g["gpu_distillation_labelling_h"]
    g["cpu_total_h"] = g["cpu_gbdt_cv_search_h"] + g["cpu_distillation_students_h"] + g["cpu_realmlp_A18_h"] + g["cpu_lipschitz_A11a_h"]
    plans[name] = {k: round(v, 2) for k, v in g.items()}
cpu_only = tfm_hours(sG_cpu * scale8, GA_full, GB) + tfm_hours(sG_cpu * scale8 * sG13_gpu / sG_gpu, GA_full, GB)
out = dict(note=__doc__.strip().splitlines()[0], inputs=dict(sG_gpu_tabpfn=sG_gpu, sG_gpu_tabicl_ne8=sG13_gpu, sG_cpu_tabpfn_6thr=sG_cpu,
           ratio_A15a_over_A2=ratio, per_table_gpu=gpu, tier_A=N_A, tier_B=N_B, seeds_A=SEEDS_A, fact_fold_cpu_s=fold_total,
           fact_tabpfn_label_cpu_s=lab, GA_full=GA_full, GA_cut=GA_cut, GB=GB),
           plans=plans, cpu_only_tfm_h_reference=round(cpu_only, 1),
           not_covered=["wide table (BlogFeedback, 280 features): MEMCAP on CPU, not timed on GPU", "E5-E7 extras (about 3-4 h CPU in plan s6)",
                        "GPU arms G1-G5 (TabM, ModernNCA, Mitra-v2, LimiX-2, Kumo; plan s6.1 [E] 8-11 GPU-h)", "lattice A11b (no py3.14 wheel)",
                        "nested labelling memory: > 2.5 GB USS on CPU (44977, 31); on GPU the host USS is about 2.6 GB"])
json.dump(out, open(f"{R}/compute_plan.json", "w"), indent=1)
print(json.dumps(out["plans"], indent=1))
print("inputs", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["inputs"].items() if k != "per_table_gpu"})

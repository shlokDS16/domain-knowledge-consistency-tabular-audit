"""P3 compute plan (PRP4-S15 lab-S15-B1, rewritten by lab-S16-P308, 2026-11-19): forward-row model of every TFM item after RULINGS P3-04 (deployed
E1), P3-06/P3-07 (additive node read-off, subset rule at k >= 2) and P3-08 (plan s10.20: shared node evaluation, unshared 5-row stop rule, A15 fixed
references, A13r-A15a E1 not read at k >= 2, tier B reduced to A2/A5 with A8 free), with E6 extras, K = 64, the jitter pass on all 31 tables, E1b joint
checks, E5, the S2 A2-nest check and the exploratory A15 reference-draw stability item.

The previous plan (P3-07, 100.15 GPU-h, 25.89 CPU-h) is kept under the key `previous_plan_P3_07` of the output file.

Writes runs/P3-compute-plan/compute_plan.json (the older runs/P2-pilot-C02-P07/compute_plan.json is NOT touched). Planning figures, not results.

Measured inputs (read from disk): GPU seconds per G unit (G = 4,200 forward rows = 21 grid points x 200 probe rows; p07_run.s_per_G) for TabPFN-3.5
(ne = 2) and TabICLv2 (ne = 8) from runs/P2-pilot-C02-P07-gpu/raw; the P07 CPU timing table for the GBDT, distillation and deep CPU terms
(copied from the previous plan file, not recomputed); n_estimators factor from k_checks.json. k per table: C02_SIGN_FILE.csv (VERIFIED rows, cap 4;
tier B: all rows of the table, cap 4). No held-out table is opened: only the sign file (metadata).
ESTIMATES (flagged in the output): probe rows = 200 on every table, calibration rows of A16 = 500, expected dominance pairs among 20 rows = 190 x 2^(1-k),
the s/row of every table = the pilot mean (the pilot tables were small; 44977 was 2x), the CPU K = 64 term (pilot search times on development tables),
E5/E7 CPU extras (plan s6: about 3-4 h), 1.15 allowance as in the earlier plan.
"""
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
OLD = json.load(open("runs/P2-pilot-C02-P07/compute_plan.json"))
KC = json.load(open("runs/P2-pilot-C02-P07/k_checks.json"))
CFG = json.load(open("analysis/revamp/main/main_config.json"))
sys.path.insert(0, "analysis/revamp/main")
import constants as K  # noqa: E402

sG = OLD["inputs"]["sG_gpu_tabpfn"]          # s per 4,200 rows, TabPFN-3.5 ne=2, RTX 5070 Ti Laptop, 6 threads host
sG13 = OLD["inputs"]["sG_gpu_tabicl_ne8"]     # TabICLv2 ne=8
NE_AUTO = [v for v in [KC.get("n_estimators_auto_over_2")] if v] or [None]
if NE_AUTO[0] is None:   # k_checks nests it under k4
    def find(d, key):
        if isinstance(d, dict):
            if key in d:
                return d[key]
            for v in d.values():
                r = find(v, key)
                if r is not None:
                    return r
        return None
    NE_AUTO = [find(KC, "n_estimators_auto_over_2")]
F_NE_DEFAULT = float(NE_AUTO[0])             # default ensemble (8 resolved) over ne = 2
ALLOW = 1.15
PROBE, GRID, FOLDS = K.PROBE_ROWS, K.NGRID + 1, K.OUTER_FOLDS   # 22 grid points: 21 quantiles + own value
NCAL = 500                                    # [estimate] A16 calibration rows per fold (30 % of about 1,700 training rows)
SUB, NREF = K.E1_SUBSET_ROWS, K.A15_N_REF + 1

rows_sign = list(csv.DictReader(open("research/revamp/topic/C02_SIGN_FILE.csv", encoding="utf-8")))


def k_of(tid, tier):
    n = sum(1 for r in rows_sign if str(r["table_id"]) == str(tid) and (tier == "B" or r["verdict"] == "VERIFIED"))
    return min(max(n, 0), K.MAX_CONSTRAINED_FEATURES)


tierA = [t for ids in CFG["tier_a"].values() for t in ids]
Dtabs = list(CFG["tier_a"]["D"])
tierB = list(CFG["tier_b_ids"])
kA = {t: k_of(t, "A") for t in tierA}
kB = {t: k_of(t, "B") for t in tierB}
kB_missing = [t for t, k in kB.items() if k == 0]
for t in kB_missing:
    kB[t] = 1   # [estimate] no sign rows: counted as k = 1 (such a table could not run anyway)


def g_cost(k):
    """Forward rows per row of the UNSHARED deployed additive predictor (plan s10.18/s10.19): 21 at k = 1, 1 + 21 k beyond (stop rule, E1b x')."""
    return 21 if k == 1 else 1 + 21 * k


def pairs(k):
    """[estimate] expected dominance pairs among SUB rows with k signed features (a pair dominates one way with probability 2^(1-k))."""
    return (SUB * (SUB - 1) / 2) * 2.0 ** (1 - k)


STOP = K.STOP_RULE_ROWS
NSTOP_ARMS = 2 if K.STOP_RULE_SORT_ARMS else 1   # node arms whose unshared predictor is re-evaluated (pava, sort)
NREF50 = K.A15_N_REF   # 50 reference rows per feature; the own evaluation is shared (base curve / base prediction)


def base_arm(k):
    """Unrepaired TabPFN/TabICL arm per fold: loss (200 rows) and E1 on 200 rows x 22 grid points x k features, every seed (P3-04)."""
    return PROBE + PROBE * GRID * k


def base_e1b(k):
    """[not in the P3-07 model] E1b(a) of the base arm (engine: dominance pairs of the 200 probe rows, cap 1,000 pairs, g(Xa) and g(Xb) = 2 rows per pair)."""
    return 0 if k == 1 else 2 * min(K.MAX_DOMINANCE_PAIRS, PROBE * (PROBE - 1) / 2 * 2.0 ** (1 - k))


def node_pair(k, seed):
    """A2 and A8a together (plan s10.20 item 1; the same F): loss 21 rows per row and feature (f0 reused from the base arm); E1 along j: 0 extra rows at k = 1,
    22 (1 + 21 (k - 1)) per row and probed feature at k >= 2 (20 rows, seed 0); E1b(a): one node evaluation of x' for both kinds (1 + 21 k per pair); stop rule
    at seed 0: the UNSHARED predictor of both arms on 5 rows x 22 points x k features."""
    loss = PROBE * 21 * k
    e1 = e1b = 0
    if k >= 2 and seed == 0:
        e1 = k * SUB * GRID * (1 + 21 * (k - 1))
        e1b = pairs(k) * (1 + 21 * k)
    stop = (NSTOP_ARMS * (k if K.STOP_RULE_ALL_FEATURES else 1) * STOP * GRID * g_cost(k)) if seed == 0 else 0
    return loss + e1 + e1b + stop


def a15_rows(k, seed, a13=False):
    """A15 with fixed, shared references (item 3): loss 50 reference rows per row and feature (own evaluation reused); E1 along j: 0 at k = 1, 22 x 50 (k - 1)
    per row and probed feature at k >= 2; E1b(a): the unshared predictor on x' (51 k per pair); stop rule: the unshared predictor on 5 rows x 22 x k features.
    a13 (A13r-A15a): E1 and E1b(a) are not read at k >= 2 (item 4), so no stop rule there either."""
    loss = PROBE * NREF50 * k
    e1 = e1b = stop = 0
    if k >= 2 and seed == 0 and not a13:
        e1 = k * SUB * GRID * NREF50 * (k - 1)
        e1b = pairs(k) * (K.A15_N_REF + 1) * k
    if seed == 0 and (k == 1 or not a13):
        stop = (k if K.STOP_RULE_ALL_FEATURES else 1) * STOP * GRID * (K.A15_N_REF + 1) * k
    return loss + e1 + e1b + stop


def a16_rows(k, seed):
    """A16 is unchanged by P3-08 (offset predictor, 1 row per row, two alphas) plus the calibration predictions."""
    loss = PROBE
    if k == 1:
        r = loss + PROBE * GRID
    elif seed != 0:
        r = loss
    else:
        r = loss + k * SUB * GRID + 2 * pairs(k)
    return 2 * r + 2 * k * 2 * NCAL


def tfm_grid_parts(k, seed, tier="A", a13=False):
    """Rows per fold of the tfm_grid (a13 = True: A13, A13r) item by arm group. Tier B: A1 and A2 (A8a is free) only (item 5)."""
    base = base_arm(k) + base_e1b(k)
    if tier == "B":
        return dict(A1=base, A2=node_pair(k, 0), A8a=0, A15a=0, A16=0)
    return dict(A1=base, A2=node_pair(k, seed), A8a=0, A15a=a15_rows(k, seed, a13), A16=a16_rows(k, seed))


def tfm_grid_fold(k, seed, tier="A", a13=False):
    return sum(tfm_grid_parts(k, seed, tier, a13).values())


out_items = {}   # item -> dict(rows, gpu_h)
by_arm = {}      # (item, arm group) -> GPU-h


def add(item, rows, s_per_G, note=""):
    h = rows * s_per_G / 4200.0 * ALLOW / 3600.0
    prev = out_items.get(item, dict(rows=0, gpu_h=0.0, note=note))
    out_items[item] = dict(rows=prev["rows"] + rows, gpu_h=prev["gpu_h"] + h, note=note or prev["note"])


# ---- tfm_grid (AB3: tier A 3 seeds, tier B seed 0 with A2/A8a only) and a13 (A3: tier A 3 seeds) ----
for t in tierA:
    for s_ in (0, 1, 2):
        add("tfm_grid", FOLDS * tfm_grid_fold(kA[t], s_), sG, "A1, A2, A8a, A15a, A16a; shared node evaluation (s10.20); subset rule at k >= 2")
        add("a13", FOLDS * tfm_grid_fold(kA[t], s_, "A", True), sG13, "A13, A13r (pava, sort, A15, A16); TabICLv2 ne=8; A13r-A15a E1 not read at k >= 2")
        for arm, r in tfm_grid_parts(kA[t], s_).items():
            by_arm[("tfm_grid", arm)] = by_arm.get(("tfm_grid", arm), 0) + FOLDS * r * sG / 4200 * ALLOW / 3600
        for arm, r in tfm_grid_parts(kA[t], s_, "A", True).items():
            by_arm[("a13", arm)] = by_arm.get(("a13", arm), 0) + FOLDS * r * sG13 / 4200 * ALLOW / 3600
for t in tierB:
    add("tfm_grid", FOLDS * tfm_grid_fold(kB[t], 0, "B"), sG)
    for arm, r in tfm_grid_parts(kB[t], 0, "B").items():
        by_arm[("tfm_grid_tierB", arm)] = by_arm.get(("tfm_grid_tierB", arm), 0) + FOLDS * r * sG / 4200 * ALLOW / 3600
# base E1b(a) rows that the P3-07 model did not price (reported separately; included in the totals above)
e1b_extra = sum(FOLDS * base_e1b(kA[t]) * 3 * (sG + sG13) / 4200 * ALLOW / 3600 for t in tierA) + sum(FOLDS * base_e1b(kB[t]) * sG / 4200 * ALLOW / 3600 for t in tierB)
hyp = 0.0
# ---- exploratory A15 reference-draw stability (item 3): 5 smallest tier-A tables (sizes unknown before the freeze: [estimate] 5 x the tier-A mean), seed 0, 2 draws,
#      each draw refits the base arm (A1_ref: loss and E1) and runs A15a (loss, E1 subset at k >= 2); no E1b(a)
for tag in K.A15_STABILITY_TAGS:
    for t in sorted(tierA, key=lambda x: kA[x])[:K.A15_STABILITY_TABLES]:   # [estimate] the 5 lowest-k tables stand in for the 5 smallest
        k = kA[t]
        r = base_arm(k) + PROBE * NREF50 * k + (k * SUB * GRID * NREF50 * (k - 1) if k >= 2 else 0) + (k * STOP * GRID * (NREF50 + 1) * k)
        add("a15_refseed", FOLDS * r, sG, "[estimate] exploratory: 2 alternative A15 reference draws, 5 smallest tier-A tables (here: 5 lowest-k tables), seed 0")
# ---- jitter (AB1): 31 tables, fold 0, three passes over the grid of every constrained feature ----
for t, k in list(kA.items()) + list(kB.items()):
    add("jitter", 3 * k * GRID * PROBE, sG, "numeric jitter floor, fold 0, 3 passes per feature grid (every held-out table)")
# ---- E6 extras (A1, tier A seed 0): ne1 (0.5x), default ensemble (F_NE_DEFAULT x), random_state 1 and 2 (1x each); A13 ne1 (1/8 of ne8) ----
for t in tierA:
    b = FOLDS * base_arm(kA[t])
    add("e6_ne", b * (0.5 + F_NE_DEFAULT + 2.0), sG, "A1 ne1, A1 default (resolved 8), A1 rs1, A1 rs2 (E1 base arm, no dominance)")
    add("e6_ne", b * (1 / 8.0) * (sG13 / sG), sG, "A13 ne1 (expressed in TabPFN-equivalent rows)")
# ---- 41-point audit grid (D tables, seed 0) ----
for t in Dtabs:
    add("e1_grid41", FOLDS * (PROBE + 42 * PROBE * kA[t]), sG, "41 quantiles + own value, A1 only")
# ---- E1b joint checks (tier A seed 0, k >= 2, fold 0): diag 20 x 7 + grid 10 x 25 points through A1, A2, A15a ----
for t in tierA:
    k = kA[t]
    if k >= 2:
        add("e1b_joint", (20 * 7 + 10 * 25) * (1 + g_cost(k) + NREF * k), sG, "A1, A2 (unshared deployed additive), A15a (unshared, 51 k rows per row)")
# ---- E5 context size (A1 and A13, tier A seed 0, 3 sizes x 5 folds) ----
for t in tierA:
    add("e5_tfm", 3 * FOLDS * base_arm(kA[t]), sG, "A1 at n_train 100/300/1000 (small contexts are faster per row: upper bound)")
    add("e5_tfm", 3 * FOLDS * base_arm(kA[t]) * (sG13 / sG), sG, "A13, same sizes (TabPFN-equivalent rows)")
# ---- S2 A2-nest (exploratory; k = 2 tier-A tables, seed 0, 20 rows per fold, additive + nested) ----
for t in tierA:
    if kA[t] == 2:
        add("a2_nest", FOLDS * SUB * (21 * 21 + 1 + g_cost(2) + 1), sG, "S2 first item cut: additive and nested A2 on 20 rows")
# ---- distillation labelling: unchanged by B1 (copied from the previous plan) ----
add("fact_labels_tfm", OLD["plans"]["small_cuts_on_gpu"]["gpu_distillation_labelling_h"] * 3600 / ALLOW * 4200 / sG, sG,
    "copied from compute_plan.json of P2-pilot-C02-P07 (1.17 h)")

def stop_gpu_h(allf, sortarms):
    """GPU-h of the unshared stop-rule re-evaluation (s10.20 item 2; seed 0, 5 rows per fold) for a setting of the two cost levers in constants.py."""
    f = (lambda k: k) if allf else (lambda k: 1)
    h = 0.0
    for kk, sg, tier, a13 in ((kA, sG, "A", False), (kB, sG, "B", False), (kA, sG13, "A", True)):
        for t, k in kk.items():
            r = (2 if sortarms else 1) * f(k) * STOP * GRID * g_cost(k)
            if tier == "A" and (k == 1 or not a13):
                r += f(k) * STOP * GRID * (K.A15_N_REF + 1) * k
            h += FOLDS * r * sg / 4200 * ALLOW / 3600
    return h


gpu_total = sum(v["gpu_h"] for v in out_items.values())
gpu_wo_nest = gpu_total - out_items["a2_nest"]["gpu_h"]

# ---- CPU side: earlier terms copied; K = 64 and E5/E7 extras added ----
oldp = OLD["plans"]["small_cuts_on_gpu"]
cpu = {k: oldp[k] for k in ("cpu_distillation_students_h", "cpu_realmlp_A18_h", "cpu_lipschitz_A11a_h")}
# K = 64 for A4, A6, A17 (native constrained search, K16 search seconds per table-fold from the P07 timing table): 4x the K = 16 search, 14 tables, 5 folds, seed 0
import pandas as pd  # noqa: E402
T = pd.read_csv("runs/P2-pilot-C02-P07/timing.csv")
nat = T[(T.item == "native3") & (T.what == "K16_search") & (T.arm.isin(["A4", "A6", "A17"]))]
s_native = float(nat.groupby("arm").wall_s.mean().sum())     # A4 + A6 + A17, seconds per table-fold at K = 16
# CPU GBDT term, REPLACED (lab-S16-P308). The P3-07 file copied 12.33 h from the P07 plan; its formula summed the pilot table-fold seconds and multiplied by the
# 5 folds again, and left the seeds out. New formula (seconds per table-fold are means over the P07 timing rows, one row per (development table, fold 0..4), seed 0):
#     cpu_gbdt_h = (S_unc + S_nat) x FOLDS x N_UNITS / 3600,  N_UNITS = 14 tier-A tables x 3 seeds + 17 tier-B tables x 1 seed = 59,
#     S_unc = mean K16_search + refit seconds of A3, A6u, A17u (item gbdt_k3, 15 table-folds), S_nat = the same for A4, A6, A17 (item native3, 3 table-folds).
# It prices the K = 16 searches and refits only; the Python read-offs of A5, A8b, A15b, A16b and the default fits are not priced (they are not in the P07 timing).
# Lower bound by table size (the pilot tables are small; 44977, the largest, is already part of the mean).
g3 = T[T.item == "gbdt_k3"]
S_unc = float(g3[g3.what.isin(["K16_search", "refit"]) & g3.arm.isin(["A3", "A6u", "A17u"])].groupby(["what", "arm"]).wall_s.mean().sum())
n3 = T[T.item == "native3"]
S_nat = float(n3[n3.what.isin(["K16_search", "refit"]) & n3.arm.isin(["A4", "A6", "A17"])].groupby(["what", "arm"]).wall_s.mean().sum())
N_UNITS = len(tierA) * len(K.TIER_A_SEEDS) + len(tierB) * len(K.TIER_B_SEEDS)
cpu["cpu_gbdt_cv_search_h"] = (S_unc + S_nat) * FOLDS * N_UNITS / 3600.0
cpu["cpu_k64_native_A4_A6_A17_h"] = s_native * (K.K_CONFIGS_BUDGET / K.K_CONFIGS) * len(tierA) * FOLDS * (6 / 8) / 3600
cpu["cpu_e5_e7_extras_h"] = 3.5
cpu = {k: cpu[k] for k in ("cpu_gbdt_cv_search_h", "cpu_distillation_students_h", "cpu_realmlp_A18_h", "cpu_lipschitz_A11a_h", "cpu_k64_native_A4_A6_A17_h", "cpu_e5_e7_extras_h")}
cpu_total = sum(cpu.values())
prev = None
_f = Path("runs/P3-compute-plan/compute_plan.json")
if _f.is_file():
    _o = json.load(open(_f))
    prev = _o.get("previous_plan_P3_07") or dict(note=_o.get("note"), items=_o.get("items"), tfm_grid_and_a13_gpu_h_by_arm_group=_o.get("tfm_grid_and_a13_gpu_h_by_arm_group"),
                                                 totals=_o.get("totals"))
res = dict(
    note="P3 compute plan after RULINGS P3-04, P3-06, P3-07 and P3-08 / plan s10.20 (forward-row model; planning figures, not results; GPU-h are lower bounds by table size)",
    previous_plan_P3_07=prev,
    items={k: dict(rows=int(v["rows"]), gpu_h=round(v["gpu_h"], 2), note=v["note"]) for k, v in out_items.items()},
    tfm_grid_and_a13_gpu_h_by_arm_group={f"{i}:{a}": round(v, 2) for (i, a), v in sorted(by_arm.items())},
    base_e1b_not_priced_in_P3_07_gpu_h=round(e1b_extra, 2),
    stop_rule_gpu_h=dict(as_frozen_in_constants=round(stop_gpu_h(K.STOP_RULE_ALL_FEATURES, K.STOP_RULE_SORT_ARMS), 2),
                         all_features_all_arms=round(stop_gpu_h(True, True), 2), all_features_pava_only=round(stop_gpu_h(True, False), 2),
                         first_feature_all_arms=round(stop_gpu_h(False, True), 2), first_feature_pava_only=round(stop_gpu_h(False, False), 2)),
    totals=dict(gpu_h=round(gpu_total, 2), gpu_h_without_a2_nest=round(gpu_wo_nest, 2), cpu_h=round(cpu_total, 2),
                cpu_terms_h={k: round(v, 2) for k, v in cpu.items()},
                previous_plan_small_cuts=dict(gpu_h=oldp["gpu_total_h"], cpu_h=oldp["cpu_total_h"])),
    k_per_tier_a_table=kA, k_tier_b=kB, k_tier_a_counts={str(i): sum(1 for v in kA.values() if v == i) for i in (1, 2, 3, 4)},
    inputs=dict(sG_gpu_tabpfn_s_per_4200_rows=sG, sG_gpu_tabicl_ne8=sG13, n_estimators_default_over_2=F_NE_DEFAULT, allowance=ALLOW, probe_rows=PROBE,
                grid_points=GRID, folds=FOLDS, subset_rows=SUB, a15_ref_rows_per_feature=NREF, s_native_k16_per_table_fold=s_native, S_unc_s_per_table_fold=S_unc, S_nat_s_per_table_fold=S_nat, cpu_gbdt_units=N_UNITS),
    measured=["sG_gpu_tabpfn", "sG_gpu_tabicl_ne8", "n_estimators_default_over_2", "k per table (sign file)", "CPU GBDT term from P07 timing.csv (formula in the script)", "other CPU terms copied from the previous plan",
              "s_native_k16_per_table_fold (P07 timing.csv, development tables)"],
    estimates=["probe rows = 200 on every table", f"A16 calibration rows = {NCAL}", "expected dominance pairs = 190 x 2^(1-k) among 20 rows",
               "s/row of every table = pilot mean (44977 was 2x; larger held-out tables are slower)", "E5 small-context rows at the full-context s/row",
               "CPU K = 64 term from development-table search times", "a15_refseed: the 5 lowest-k tier-A tables stand in for the 5 smallest (sizes unknown before the freeze)", "expected dominance pairs for base E1b(a) capped at 1,000 per fold", "E5/E7 CPU extras 3.5 h (plan s6: 3-4 h)", "1.15 allowance",
               "tier-B k from sign-file rows (cap 4); a table with no sign row is counted as k = 1"],
    not_covered=OLD["not_covered"] + ["CPU read-off loops of the repaired arms (A5, A8b, A15b, A16b on CPU, and the Python node and A15 read-offs of the TFM arms) are not priced",
                                     "the 12.33 h GBDT term of P3-07 is replaced by the formula above (the old one multiplied fold sums by 5 folds again and omitted seeds)",
                                     "GPU s/row of the larger held-out tables exceeds the pilot mean (44977 ran 2x): every GPU figure is a lower bound by table size"],
    tier_b_without_sign_rows=kB_missing)
Path("runs/P3-compute-plan").mkdir(parents=True, exist_ok=True)
json.dump(res, open("runs/P3-compute-plan/compute_plan.json", "w"), indent=1)
print(json.dumps(dict(items=res["items"], totals=res["totals"], k_counts=res["k_tier_a_counts"]), indent=1))

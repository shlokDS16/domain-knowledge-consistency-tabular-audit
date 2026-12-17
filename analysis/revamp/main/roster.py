"""Arm roster, item graph, tier/seed rules, device split and run order of the C02 main study.

Plan: research/revamp/topic/C02_HELDOUT_PLAN.md s2 (arms, lines 59-131), s5 line 181 (seed coverage), s10.4 (devices), s10.5 (cuts,
run order), s10.6 (memory). Tables and tiers come from main_config.json; there are no data rows in this file.

An ITEM is the unit of one process: (table, seed, item). Items group arms that share forward passes or a tuning search.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from constants import (A15_STABILITY_TABLES, CPU_USS_CAP_GB, GPU_HOST_CAP_GB, GPU_RUN_MIN_FREE_GB, GPU_TEACHER_MIN_FREE_GB, TIER_A_SEEDS, TIER_B_SEEDS)

# --------------------------------------------------------------------------------------------------------------------
# Arms (plan s2 table, lines 63-87). device: 'gpu' = needs TFM forward passes (s10.4 line 278-280); 'cpu' otherwise.
# --------------------------------------------------------------------------------------------------------------------
ARMS = {
    # TFMs (audit subjects)
    "A1": dict(what="TabPFN-3.5 unconstrained, n_estimators=2", family="tfm", device="gpu", confirmatory=True),
    "A13": dict(what="TabICLv2 unconstrained, n_estimators=8", family="tfm", device="gpu"),
    "A13r": dict(what="TabICLv2 + repairs A2/A8/A15/A16", family="tfm_repair", device="gpu"),
    "A18": dict(what="RealMLP K=16", family="deep", device="cpu"),
    # GBDT
    "A3": dict(what="LightGBM unconstrained, inner 5-fold CV K=16 (s10.3)", family="gbdt", device="cpu", confirmatory=True),
    "A4": dict(what="LightGBM native monotone, inner 5-fold CV K=16", family="gbdt_native", device="cpu", confirmatory=True),
    "A6u": dict(what="XGBoost unconstrained", family="gbdt", device="cpu"),
    "A6": dict(what="XGBoost native monotone", family="gbdt_native", device="cpu", confirmatory=True),
    "A17u": dict(what="CatBoost unconstrained (also factorial teacher G)", family="gbdt", device="cpu"),
    "A17": dict(what="CatBoost native monotone", family="gbdt_native", device="cpu", confirmatory=True),
    # EBM, nets, GAM
    "A9u": dict(what="EBM unconstrained", family="ebm", device="cpu"),
    "A9": dict(what="EBM monotone_constraints at fit", family="ebm_native", device="cpu"),
    "A9m": dict(what="EBM monotonize after fit", family="ebm_native", device="cpu"),
    "A11a": dict(what="Lipschitz monotone net (monotonenorm)", family="mono_net", device="cpu"),
    "A11b": dict(what="Calibrated lattice (pytorch-lattice 0.2.0; single lattice, at most 20 non-constant features; AM-03)", family="mono_net", device="cpu"),
    "A11c": dict(what="MonoDense (monotonic-nn or own reimplementation)", family="mono_net", device="cpu"),
    "A11d": dict(what="pyGAM monotone spline GAM", family="gam", device="cpu"),
    "A11e": dict(what="Calibrated linear (pytorch-lattice 0.2.0 CalibratedLinear; exploratory, descriptive, never pooled with A11b; AM-03)", family="mono_net", device="cpu", exploratory=True),
    # post-hoc repairs
    "A2": dict(what="TabPFN-3.5 + grid PAVA", family="repair", base="A1", device="gpu", confirmatory=True),
    "A5": dict(what="LightGBM + grid PAVA", family="repair", base="A3", device="cpu"),
    "A8a": dict(what="TabPFN-3.5 + rearrangement", family="repair", base="A1", device="gpu"),
    "A8b": dict(what="LightGBM + rearrangement", family="repair", base="A3", device="cpu"),
    "A15a": dict(what="TabPFN-3.5 + prediction rule reshaping", family="repair", base="A1", device="gpu"),
    "A15b": dict(what="LightGBM + prediction rule reshaping", family="repair", base="A3", device="cpu"),
    "A16a": dict(what="TabPFN-3.5 + conformal alignment (tolerance-based)", family="repair", base="A1", device="gpu"),
    "A16b": dict(what="LightGBM + conformal alignment (tolerance-based)", family="repair", base="A3", device="cpu"),
    # distillation factorial (s2.2); R0/R1 are hold-out-tuned fits and NOT A3/A4 (s10.8 line 305)
    "R0": dict(what="factorial cell: raw labels, constraint off (hold-out tuned)", family="factorial", device="cpu"),
    "R1": dict(what="factorial cell: raw labels, constraint on (hold-out tuned)", family="factorial", device="cpu"),
    "A21": dict(what="T0: TabPFN teacher OOF soft labels + augmentation, off", family="factorial", device="gpu"),
    "A22": dict(what="T1: same, native monotone on", family="factorial", device="gpu"),
    "A23": dict(what="G0: non-TFM teacher (A17u), off", family="factorial", device="cpu"),
    "A24": dict(what="G1: non-TFM teacher (A17u), on", family="factorial", device="cpu"),
    # baselines
    "A10": dict(what="sign-constrained linear/logistic", family="baseline", device="cpu"),
    "A19": dict(what="kNN tuned K=16", family="baseline", device="cpu"),
    "A20": dict(what="constant (training mean or prior)", family="baseline", device="cpu"),
    # GPU arms pending owner approval per job (plan s2 line 87; OI-023); never confirmatory
    "G1": dict(what="TabM", family="gpu_pending", device="gpu", pending_owner=True),
    "G2": dict(what="ModernNCA", family="gpu_pending", device="gpu", pending_owner=True),
    "G3": dict(what="Mitra-v2", family="gpu_pending", device="gpu", pending_owner=True),
    "G4": dict(what="LimiX-2 (non-commercial weights)", family="gpu_pending", device="gpu", pending_owner=True),
    "G5": dict(what="Kumo-Tabular-Small", family="gpu_pending", device="gpu", pending_owner=True),
}

# --------------------------------------------------------------------------------------------------------------------
# Items. scope: 'A3' = tier A, 3 seeds; 'A1' = tier A seed 0; 'AB3' = tier A 3 seeds + tier B seed 0; 'AB1' = tier A and B seed 0;
#               'D1' = D-class tier-A tables seed 0 (cut c2, s10.5 line 286). Order = within-table run order (cheap CPU first).
# --------------------------------------------------------------------------------------------------------------------
ITEMS = {
    # ---- jitter floor first (plan s10.12: measured on every held-out table at the frozen device before the VPR rows that use the flat-row
    # rule; S15 change: scope was 'D1', the plan text says every held-out table, so it is 'AB1' = tier A and B at seed 0) ----
    "jitter": dict(arms=["A1"], device="gpu", scope="AB1", exploratory=False, note="numeric jitter floor, every table, seed 0 (s10.12); context for the tolerance, input to the flat-row rule"),
    # ---- confirmatory and price arms ----
    "gbdt_lgb": dict(arms=["A3", "A4", "A5", "A8b", "A15b", "A16b"], device="cpu", scope="AB3", exploratory=False),
    "gbdt_xgb": dict(arms=["A6u", "A6"], device="cpu", scope="AB3", exploratory=False),
    "gbdt_cat": dict(arms=["A17u", "A17"], device="cpu", scope="AB3", exploratory=False),
    "ebm": dict(arms=["A9u", "A9", "A9m"], device="cpu", scope="AB3", exploratory=False),
    "baselines": dict(arms=["A10", "A19", "A20"], device="cpu", scope="AB3", exploratory=False),
    "deep": dict(arms=["A18"], device="cpu", scope="A1", exploratory=False),
    "mono_nets": dict(arms=["A11a", "A11b", "A11c", "A11d", "A11e"], device="cpu", scope="A1", exploratory=False),
    "tfm_grid": dict(arms=["A1", "A2", "A8a", "A15a", "A16a"], device="gpu", scope="AB3", exploratory=False),
    "a13": dict(arms=["A13", "A13r"], device="gpu", scope="A3", exploratory=False),   # cut c3: tier A only (s10.5 line 287)
    # AM-11 (OI-037, plan s3 line 135 (i)): the unclipped marginal-quantile grid, A1 (GPU) with A3 as the CPU companion; arms keep their own labels so the
    # rows never mix with A1 / A3. Sensitivity reported beside H1 / H1c; it enters no confirmatory test (exploratory flag = outside the confirmatory set).
    "e1_marg_tfm": dict(arms=["A1_marg"], device="gpu", scope="A3", exploratory=True, note="AM-11 sensitivity (i): marginal quantile grid, A1, tier A, 3 seeds"),
    "e1_marg_lgb": dict(arms=["A3_marg"], device="cpu", scope="A3", exploratory=True, note="AM-11 sensitivity (i): marginal quantile grid, A3, tier A, 3 seeds"),
    # plan s10.20 item 3: exploratory stability of the A15 reference draw (two alternative draws, A15a only); outside the confirmatory set
    "a15_refseed": dict(arms=["A15a"], device="gpu", scope="S5", exploratory=True,
                        note="s10.20 item 3: two alternative A15 reference seeds, the 5 smallest tier-A tables (by n_rows in table_meta.json), seed 0"),
    # ---- distillation factorial: labelling on GPU (host cap 4 GB, launch at >= 4.5 GB free), students on CPU ----
    "fact_labels_tfm": dict(arms=["A21", "A22"], device="gpu", scope="A3", exploratory=False, mem="teacher",
                            note="TabPFN teacher OOF + augmentation labels (s10.4 lines 279-280)"),
    "fact_students": dict(arms=["R0", "R1", "A21", "A22", "A23", "A24"], device="cpu", scope="A3", exploratory=False,
                          needs=["fact_labels_tfm"], note="A23/A24 label with A17u on CPU; students use the real-row 80/20 hold-out (s10.3)"),
    # ---- exploratory checks (not arms) ----
    "e1_grid41": dict(arms=["A1"], device="gpu", scope="D1", exploratory=True, note="41-point audit grid, cut c2"),
    "e1b_joint": dict(arms=["A1", "A2", "A15a"], device="gpu", scope="A1", exploratory=True, note="E1b (b) diagonal path and (c) 5x5 grid"),
    "a2_nest": dict(arms=["A2", "A2-nest"], device="gpu", scope="A1", exploratory=True, note="S2 (s10.18): nested against additive A2, k = 2 tables only, 20 probe rows; first item cut if over budget"),
    "e5_tfm": dict(arms=["A1", "A13"], device="gpu", scope="A1", exploratory=True, note="E5 context size"),
    "e5_gbdt": dict(arms=["A3"], device="cpu", scope="A1", exploratory=True, note="E5 context size"),
    "e6_ne": dict(arms=["A1", "A13"], device="gpu", scope="A1", exploratory=True, note="n_estimators and random_state spread"),
    "e7_sim": dict(arms=["A1", "A3"], device="cpu", scope="SIM", exploratory=True, note="simulated monotone truth, 20 repeats"),
    "e9_ablation": dict(arms=["A21", "A22"], device="cpu", scope="A1", exploratory=True, needs=["fact_students"]),
    "e10_cp": dict(arms=["A4", "A6", "A17", "A9", "A9m", "A11a", "A11b", "A11c", "A11d", "A22"], device="cpu", scope="A1", exploratory=True),
    "gbdt_k64": dict(arms=["A4_K64", "A6_K64", "A17_K64"], device="cpu", scope="A1", exploratory=True, note="K = 64 budget check, tier A seed 0 (s10.16)"),
    "gpu_pending": dict(arms=["G1", "G2", "G3", "G4", "G5"], device="gpu", scope="A1", exploratory=True, pending_owner=True),
}
# Plan s10.20 item 5: arms that are never scheduled on tier B (tier B runs A2 and A5 at seed 0, with A8a and A8b as free by-products).
TIER_B_EXCLUDED_ARMS = ("A15a", "A15b", "A16a", "A16b", "A13r")


def item_arms(item, tier):
    """Arms of an item that are scheduled for a tier (s10.20 item 5): on tier B the A15, A16 and A13r repair arms are dropped."""
    arms = ITEMS[item]["arms"]
    return [a for a in arms if not (tier == "B" and a in TIER_B_EXCLUDED_ARMS)]


# Items that run a TFM (TabPFN or TabICLv2) forward pass. Red-team F4 (REDTEAM_C02_S8_SIGNOFF): ONE device for all of them in the whole
# study. They follow `tfm_device`, not the item's nominal 'gpu' flag, so "all TFM arms on CPU" is one switch, never a per-table mix.
TFM_ITEMS = ("tfm_grid", "a13", "a15_refseed", "fact_labels_tfm", "e1_grid41", "e1b_joint", "a2_nest", "e5_tfm", "e6_ne", "jitter", "e1_marg_tfm")
ITEM_ORDER = list(ITEMS)   # dict order is the within-table order

# Items with an executor (S15: all of them). 'gpu_pending' raises OwnerApprovalRequired and 'e7_sim' has no table (run with run_main --sim);
# the plan never schedules either one unless the owner approves (gpu_pending) or the sim flag is used.
EXECUTORS_PORTED = tuple(ITEMS)


@dataclass(frozen=True)
class Unit:
    table: str
    tier: str            # 'A' or 'B'
    source_class: str    # 'D', 'B' or '' (tier B)
    seed: int
    item: str

    @property
    def key(self):
        return f"{self.table}__s{self.seed}__{self.item}"


def table_sort_key(tid):
    """Table-id order of plan s10.5 line 295: numeric ids ascending, then non-numeric ids (e.g. UCI-304) by name [NV: the plan does not
    say where UCI-304 sorts; it is placed last because it is the wide, memory-critical table]."""
    return (0, int(tid), "") if str(tid).isdigit() else (1, 0, str(tid))


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tier_a_tables(cfg):
    """List of (table_id, source_class) in table-id order."""
    rows = [(t, c) for c, ids in cfg["tier_a"].items() for t in ids]
    return sorted(rows, key=lambda r: table_sort_key(r[0]))


def tier_b_tables(cfg):
    """Tier B in a random order fixed with seed 0 (plan s10.5 line 295-296)."""
    ids = sorted(cfg["tier_b_ids"], key=table_sort_key)
    random.Random(cfg.get("tier_b_order_seed", 0)).shuffle(ids)
    return ids


def item_applies(item, tier, source_class, seed):
    """Seed and tier rule of an item (plan s5 line 181 and s10.5)."""
    sc = ITEMS[item]["scope"]
    if sc == "AB3":
        return (tier == "A" and seed in TIER_A_SEEDS) or (tier == "B" and seed in TIER_B_SEEDS)
    if sc == "A3":
        return tier == "A" and seed in TIER_A_SEEDS
    if sc == "A1":
        return tier == "A" and seed == 0
    if sc == "AB1":
        return seed == 0
    if sc == "S5":
        return tier == "A" and seed == 0   # restricted to the 5 smallest tier-A tables in work_plan (needs table sizes)
    if sc == "D1":
        return tier == "A" and source_class == "D" and seed == 0
    if sc == "SIM":
        return False   # simulation has no table; run by its own script call, never in the table plan
    raise ValueError(sc)


def item_device(item, tfm_device="cuda"):
    """Effective device of an item: TFM items follow tfm_device (F4), the rest use their nominal device."""
    if item in TFM_ITEMS:
        return "gpu" if tfm_device in ("cuda", "gpu") else "cpu"
    return ITEMS[item]["device"]


def smallest_tier_a(cfg, meta, n=A15_STABILITY_TABLES):
    """The n smallest tier-A tables by `n_rows` of the post-freeze table_meta.json (written by the data-steward; ties by table-id order). Returns []
    when any tier-A table has no n_rows, so the exploratory stability item is then not scheduled (it never blocks the study)."""
    tm = (meta or {}).get("table_meta", {})
    ids = [t for t, _ in tier_a_tables(cfg)]
    if not ids or any(tm.get(t, {}).get("n_rows") is None for t in ids):
        return []
    return sorted(ids, key=lambda t: (tm[t]["n_rows"], table_sort_key(t)))[:n]


def work_plan(cfg, device, include_pending=False, items=None, tables=None, exploratory=True, tfm_device="cuda", meta=None):
    """Ordered list of Units for one device. Order = tier A in table-id order, then tier B in the seed-0 random order (s10.5);
    inside a table by seed then ITEM_ORDER. device 'cpu' or 'cuda'; only items of that device are returned, so a GPU item can never be
    scheduled by a CPU launch. Pending-owner items are dropped unless include_pending."""
    dev = "gpu" if device in ("cuda", "gpu") else "cpu"
    small = set(smallest_tier_a(cfg, meta))
    seq = [(t, "A", c) for t, c in tier_a_tables(cfg)] + [(t, "B", "") for t in tier_b_tables(cfg)]
    plan = []
    for t, tier, c in seq:
        if tables and t not in tables:
            continue
        seeds = TIER_A_SEEDS if tier == "A" else TIER_B_SEEDS
        for s in seeds:
            for it in ITEM_ORDER:
                spec = ITEMS[it]
                if item_device(it, tfm_device) != dev or not item_applies(it, tier, c, s):
                    continue
                if spec.get("pending_owner") and not include_pending:
                    continue
                if spec["scope"] == "S5" and t not in small:
                    continue
                if spec["exploratory"] and not exploratory:
                    continue
                if items and it not in items:
                    continue
                plan.append(Unit(t, tier, c, s, it))
    return plan


def memory_limits(item, device):
    """Memory caps (plan s10.6 lines 313-314, s10.4 lines 279-280, s10.13). `device` is the EFFECTIVE device of the item
    (use item_device(item, tfm_device)), not its nominal flag.
    - Teacher labelling on the GPU, and (P3-02, PRP4-S14, 2026-11-19) every TFM item whose effective device is the GPU
      (A1, A2, A8, A15a, A16, E1 grids, jitter, E1b, E6, A13, A13r): 4 GB USS host cap, launch only at >= 4.5 GB free RAM.
      This is a device class fixed before any held-out table is opened, not a raise of the CPU-arm cap.
      AM-04 (2026-11-20): the 4.5 GB is checked once at launch (launch_free_gb, run_main.launch_check); during the unit the
      free-RAM floor is GPU_RUN_MIN_FREE_GB (min_free_gb, models.guard). Before AM-04 the 4.5 GB was applied during the unit too,
      stricter than the plan, so a unit (about 2.6 GB host) could not run below about 7.1 GB free.
    - Everything else, TFM items on CPU included: 2.5 GB USS cap (s10.13, unchanged), breach recorded as MEMCAP, never retried."""
    gpu = device in ("cuda", "gpu")
    if ITEMS[item].get("mem") == "teacher" or (item in TFM_ITEMS and gpu):
        return dict(cap_gb=GPU_HOST_CAP_GB, launch_free_gb=GPU_TEACHER_MIN_FREE_GB, min_free_gb=GPU_RUN_MIN_FREE_GB)
    return dict(cap_gb=CPU_USS_CAP_GB, launch_free_gb=0.5, min_free_gb=0.5)

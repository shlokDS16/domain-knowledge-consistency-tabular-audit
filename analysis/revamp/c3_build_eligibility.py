"""C-3 candidate eligibility list (CONF_PLAN_S36_DRAFT.md sections 2.1 and 4.9).

Metadata only: OpenML suite, task and dataset-description JSON. No dataset file is downloaded, no
run output is read. Deterministic: every OpenML response is cached in c3_openml_cache.json (next to
the CSV); the CSV is a pure function of that cache plus the constants below. No randomness, no
ranking: rows are sorted by OpenML id. NOT FROZEN; no draw is made here.

Usage (from the project root):
  python -I analysis/revamp/c3_build_eligibility.py            # use cache; fetch only what is missing
  python -I analysis/revamp/c3_build_eligibility.py --refresh  # re-fetch everything, rewrite the cache
  python -I analysis/revamp/c3_build_eligibility.py --with-suite 271,269  # v2: add suites (see EXTRA_SUITES);
      writes c3_eligibility_candidate_v2.csv and c3_eligibility_candidate_v2_stats.json; the original
      outputs and the original cache are not touched (extra metadata goes to c3_openml_cache_v2_extra.json).
  python -I analysis/revamp/c3_build_eligibility.py --c3-final  # FINAL list (implies --with-suite 271,269): v2 pool,
      scope binary + regression, then the exclusions in FINAL RULES below; writes c3_eligibility_final.csv/.md5/.md
      and c3_eligibility_final_stats.json. The v1 and v2 outputs are not touched.
Without --with-suite and --c3-final the behaviour and the output bytes are unchanged.
"""
import csv, hashlib, json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "research/revamp/design"
CACHE = OUT_DIR / "c3_openml_cache.json"
CSV_OUT = OUT_DIR / "c3_eligibility_candidate.csv"
STATS_OUT = OUT_DIR / "c3_eligibility_candidate_stats.json"
API = "https://www.openml.org/api/v1/json"

SUITES = {"457": "TabArena-v0.1", "99": "OpenML-CC18", "353": "OpenML-CTR23"}
# Optional suites for the v2 pool (--with-suite). Later suites rank after earlier ones in the dedupe preference.
EXTRA_SUITES = {"271": "AMLB-classification", "269": "AMLB-regression", "293": "AMLB-training"}
CACHE_X = OUT_DIR / "c3_openml_cache_v2_extra.json"
CSV_OUT_V2 = OUT_DIR / "c3_eligibility_candidate_v2.csv"
STATS_OUT_V2 = OUT_DIR / "c3_eligibility_candidate_v2_stats.json"
# Study (main-study) tables: 31 ids = tier A + tier B of analysis/revamp/main/main_config.json
# (AM-15, AM-16, AM-17 used subsets of these; checked: no id outside this set appears in their
# runs/*/results file names). UCI-304 (BlogFeedback) is not on OpenML.
STUDY_IDS = [1068, 1050, 1480, 1510, 44972, 46932, 1590, 42192, 196, 982, 46929, 46919, 46950,
             38, 44, 44956, 44960, 44962, 44970, 44974, 44984, 44990, 44992, 44994, 45012,
             46920, 46922, 46940, 46956, 46962]
STUDY_NONOPENML = ["UCI-304 (BlogFeedback)"]
# Development tables: C02_HELDOUT_PLAN.md line 11 (six regression/clf) and DATA_LANDSCAPE.md line 113 (eight clf).
DEV_IDS = [44957, 44959, 44977, 31, 37, 1067, 1487, 1489, 40983, 46941, 46963]
# Same-source pairs that neither name nor URL reveal (C02_HELDOUT_PLAN.md section 1.1 lines 11-12).
ALIAS = {46934: 44977,   # houses = California housing (dev 44977)
         46964: 44972,   # wine_quality = red wine source (study 44972)
         }
# NASA MDP defect family: precedent C02_HELDOUT_PLAN.md 1.1 (jm1 dropped as sibling of dev kc1).
NASA_URL = "openscience.us/repo/defect/mccabehalsted"
NASA_NAMES = {"cm1", "jm1", "kc1", "kc2", "mc1", "mc2", "mw1", "pc1", "pc2", "pc3", "pc4", "pc5"}
MAX_P, MIN_N, MIN_CLASSES, MAX_CLASSES = 100, 500, 2, 10
KEEP_FIELDS = ["name", "version", "licence", "original_data_url", "default_target_attribute",
               "status", "upload_date", "md5_checksum", "parquet_url", "file_id"]


# ---------------------------------------------------------------- FINAL RULES (--c3-final only)
CACHE_F = OUT_DIR / "c3_openml_cache_final_extra.json"   # metadata of previously used ids not in the v2 cache + descriptions
CSV_OUT_F = OUT_DIR / "c3_eligibility_final.csv"
MD5_OUT_F = OUT_DIR / "c3_eligibility_final.csv.md5"
STATS_OUT_F = OUT_DIR / "c3_eligibility_final_stats.json"
EXCLUDE_IDS_ETHICS = {531: "controller rule: OpenML 531 (boston) excluded by id"}
ETHICS_RE = r"ethic|racis[mt]|\bmoral"        # searched in the OpenML description text (reviewed: broader tokens only matched "discriminate", a column file name "racial.dat" and "sensitivity analysis")
# Licence classes. Missing / NA / unknown excluded; public, CC (incl. NC, SA), GPL, MIT, DbCL, "Public"/"Public Domain" kept.
LICENCE_UNKNOWN = {"", "na", "n/a", "none", "unknown", "?"}
# Index pages that cover many unrelated tables: equal URL is not evidence of same source for these.
GENERIC_URLS = {"dcc.fc.up.pt/~ltorgo/regression/datasets.html", "automl.chalearn.org/data",
                "madm.eu/downloads"}
# Explicit same-source aliases beyond name / URL equality (metadata reading, written before any outcome).
NEAR_ALIAS = [
    (42731, 44989, "house_sales = kings_county (same Kaggle King County table)"),
    (29, 40981, "credit-approval and statlog Australian credit (same UCI credit-approval family)"),
]
# Housing-price near-source family named by the controller; precedence rule applies inside it.
HOUSING_FAMILY = [574, 42563, 42731, 44989, 46942]


def used_ids():
    """Every OpenML id this project already used: data/manifest.jsonl, runs/*/config*.json dataset lists,
    runs/*/contexts_index.csv (dataset_id column) and runs/** file names (<id>__..., dataset_<id>). Names only; no result is opened."""
    ids = {}
    def add(i, where):
        ids.setdefault(int(i), set()).add(where)
    for l in (ROOT / "data/manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            x = json.loads(l)
            if x.get("openml_id"):
                add(x["openml_id"], "manifest")
    def walk(o, key=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, k)
        elif isinstance(o, list):
            for v in o:
                walk(v, key)
        elif isinstance(o, int) and not isinstance(o, bool) and re.search(r"dataset|openml|^did", key):
            add(o, "runs_config")
    runs = ROOT / "runs"
    for f in sorted(runs.glob("*/config*.json")):
        try:
            walk(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    for f in sorted(runs.glob("*/contexts_index.csv")):
        with f.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r.get("dataset_id") or "").strip().isdigit():
                    add(r["dataset_id"], "runs_contexts_index")
    pat1, pat2 = re.compile(r"^(\d{2,6})__"), re.compile(r"dataset_(\d{2,6})")
    import os
    for root, _, files in os.walk(runs):
        for fn in files:
            m = pat1.match(fn) or pat2.search(fn)
            if m:
                add(m.group(1), "runs_file_name")
    return ids


def get(url):
    for _ in range(4):
        try:
            return json.load(urllib.request.urlopen(url, timeout=90))
        except Exception as e:  # noqa
            err = e
    raise RuntimeError(f"{url}: {err}")


def load_cache(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return {"studies": {}, "tasks": {}, "data": {}}


def build_cache(c, suites=None, write=True):
    SUITES_ = SUITES if suites is None else suites
    for s in SUITES_:
        if s not in c["studies"]:
            st = get(f"{API}/study/{s}")["study"]
            c["studies"][s] = {"name": st["name"], "task_id": st["tasks"]["task_id"],
                               "data_id": st["data"]["data_id"]}
        tids = c["studies"][s]["task_id"]
        if s not in c["tasks"]:
            r = get(f"{API}/task/list/task_id/{','.join(tids)}/limit/500")["tasks"]["task"]
            c["tasks"][s] = [{"task_id": t["task_id"], "did": t["did"], "name": t["name"],
                              "task_type": t["task_type"],
                              "target": next((i["value"] for i in t["input"] if i["name"] == "target_feature"), ""),
                              "q": {x["name"]: float(x["value"]) for x in t["quality"]}} for t in r]
    need = set()
    for s in SUITES_:
        need |= {t["did"] for t in c["tasks"][s]}
    need |= set(STUDY_IDS) | set(DEV_IDS)
    need = sorted(i for i in need if str(i) not in c["data"])

    def one(i):
        d = get(f"{API}/data/{i}")["data_set_description"]
        return str(i), {k: d.get(k, "") for k in KEEP_FIELDS}
    with ThreadPoolExecutor(8) as ex:
        for k, v in ex.map(one, need):
            c["data"][k] = v
    if write:
        CACHE.write_text(json.dumps(c, sort_keys=True, indent=0), encoding="utf-8")
    return c


def norm_name(n):
    return re.sub(r"[^a-z0-9]", "", n.lower())


def norm_url(u):
    u = (u or "").strip().lower()
    u = re.sub(r"^https?://(www\.)?", "", u).rstrip("/")
    return u


def main():
    refresh = "--refresh" in sys.argv
    extra = []
    final = "--c3-final" in sys.argv
    if final:
        extra = ["271", "269"]
    if "--with-suite" in sys.argv:
        extra = sys.argv[sys.argv.index("--with-suite") + 1].split(",")
        assert not final or extra == ["271", "269"], "--c3-final implies --with-suite 271,269"
        assert all(e in EXTRA_SUITES for e in extra), f"unknown suite; known: {list(EXTRA_SUITES)}"
    suites = dict(SUITES)
    if not extra:
        c = build_cache(load_cache(refresh))
        csv_out, stats_out = CSV_OUT, STATS_OUT
    else:
        for e in extra:
            suites[e] = EXTRA_SUITES[e]
        base = load_cache(False)
        assert base["data"], "base cache missing; run without --with-suite first"
        c = json.loads(json.dumps(base))
        if CACHE_X.exists() and not refresh:
            x = json.loads(CACHE_X.read_text(encoding="utf-8"))
            for k in ("studies", "tasks", "data"):
                c[k].update(x[k])
        c = build_cache(c, suites, write=False)
        xo = {k: {i: v for i, v in c[k].items() if i not in base[k]} for k in ("studies", "tasks", "data")}
        if not final:   # --c3-final never rewrites the v2 cache (build_cache already writes nothing when write=False)
            CACHE_X.write_text(json.dumps(xo, sort_keys=True, indent=0), encoding="utf-8")
        csv_out, stats_out = CSV_OUT_V2, STATS_OUT_V2
    # --- one record per OpenML dataset id in the three suites
    recs = {}
    for s in sorted(suites):
        for t in c["tasks"][s]:
            r = recs.setdefault(t["did"], {"id": t["did"], "name": t["name"], "task_type": t["task_type"],
                                           "suites": [], "q": t["q"], "target": t["target"]})
            if suites[s] not in r["suites"]:
                r["suites"].append(suites[s])
    for i in STUDY_IDS + DEV_IDS:  # study/dev ids not in any suite (none expected) still need a record for grouping
        if i not in recs:
            d = c["data"][str(i)]
            recs[i] = {"id": i, "name": d["name"], "task_type": "?", "suites": [], "q": {}, "target": ""}
    for i, r in recs.items():
        d = c["data"][str(i)]
        r["url"] = norm_url(d["original_data_url"])
        r["licence"] = d["licence"]
        r["norm"] = norm_name(r["name"])
        q = r["q"]
        r["n"] = int(q["NumberOfInstances"]) if q else ""
        r["p"] = int(q["NumberOfFeatures"]) - 1 if q else ""      # target excluded
        r["classes"] = int(q.get("NumberOfClasses", 0)) if q else ""
        r["task"] = {"Supervised Classification": "clf", "Supervised Regression": "reg"}.get(r["task_type"], "other")
    seen, dev = set(STUDY_IDS), set(DEV_IDS)

    # --- same-source test against study/development tables. PAIRWISE, never transitive (a chain through a
    # shared generic URL would drop unrelated tables). Same source = equal normalised name, equal non-empty
    # original_data_url, explicit alias, or both in the NASA MDP defect family (precedent: jm1 dropped as kc1 sibling).
    def is_nasa(r):
        return NASA_URL in r["url"] or r["norm"] in NASA_NAMES

    def same_source(i, j):
        a, b = recs[i], recs[j]
        return (a["norm"] == b["norm"] or (a["url"] != "" and a["url"] == b["url"])
                or ALIAS.get(i) == j or ALIAS.get(j) == i or (is_nasa(a) and is_nasa(b)))

    # --- filters in the order the plan states them
    rows, counts = [], {}
    counts["raw suite datasets (ids)"] = len(recs) - sum(1 for i, r in recs.items() if not r["suites"])
    for i in sorted(recs):
        r = recs[i]
        reason = ""
        if not r["suites"]:
            reason = "not in a suite"
        elif r["task"] == "other":
            reason = "filter:task type"
        elif r["p"] > MAX_P:
            reason = f"filter:p>{MAX_P}"
        elif r["n"] < MIN_N:
            reason = f"filter:n<{MIN_N}"
        elif r["task"] == "clf" and not (MIN_CLASSES <= r["classes"] <= MAX_CLASSES):
            reason = f"filter:classes not in {MIN_CLASSES}-{MAX_CLASSES}"
        r["reason"] = reason
    if any(recs[i]["reason"] == "not in a suite" for i in seen | dev):
        pass  # study/dev ids outside the suites are only used for grouping
    counts["after structural filters"] = sum(1 for r in recs.values() if not r["reason"])

    # within-pool duplicates (plan: de-duplicated by dataset name, DATA_LANDSCAPE.md lines 11 and 71): one id per
    # normalised name; TabArena copy preferred ("TabArena first", DATA_LANDSCAPE.md line 121), then lowest id.
    def pref(i):
        base_suites = set(SUITES.values())
        return (0 if "TabArena-v0.1" in recs[i]["suites"] else 1 if base_suites & set(recs[i]["suites"]) else 2, i)
    byname = {}
    for i, r in recs.items():
        if not r["reason"] and i not in seen and i not in dev:  # study/dev ids stay in the pool and are removed by id below
            byname.setdefault(r["norm"], []).append(i)
    for g in byname.values():
        g = sorted(g, key=pref)
        for i in g[1:]:
            recs[i]["reason"] = f"duplicate_of:{g[0]}"
    counts["pool after de-duplication"] = sum(1 for r in recs.values() if not r["reason"])

    for i in sorted(recs):
        r = recs[i]
        if r["reason"]:
            continue
        sj = sorted(j for j in seen if j != i and same_source(i, j))
        dj = sorted(j for j in dev if j != i and same_source(i, j))
        if i in seen:
            r["reason"] = "study_table"
        elif i in dev:
            r["reason"] = "development_table"
        elif sj:
            r["reason"] = "same_source_as_study_table:" + "/".join(map(str, sj))
        elif dj:
            r["reason"] = "same_source_as_development_table:" + "/".join(map(str, dj))
        if i in seen:
            counts["removed: study tables (by id)"] = counts.get("removed: study tables (by id)", 0) + 1
        elif i in dev:
            counts["removed: development tables (by id)"] = counts.get("removed: development tables (by id)", 0) + 1
        elif r["reason"].startswith("same_source"):
            counts["removed: same source as a study/development table"] = counts.get(
                "removed: same source as a study/development table", 0) + 1
    counts["eligible"] = sum(1 for r in recs.values() if not r["reason"] and r["suites"])

    if final:
        return final_stage(recs, c, counts, same_source, pref)
    out = []
    for i in sorted(recs):
        r = recs[i]
        if not r["suites"]:
            continue
        out.append({"id": i, "name": r["name"], "source": r["url"] or "(none on OpenML)", "n": r["n"], "p": r["p"],
                    "task": r["task"], "suite": "+".join(r["suites"]), "removal_reason": r["reason"],
                    "classes": r["classes"] if r["task"] == "clf" else "", "licence": r["licence"],
                    "est_raw_bytes_upper": r["n"] * (r["p"] + 1) * 8})
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    elig = [o for o in out if not o["removal_reason"]]
    stats = {"counts": counts, "eligible_by_task": {t: sum(1 for o in elig if o["task"] == t) for t in ("clf", "reg")},
             "eligible_est_raw_bytes_upper": sum(o["est_raw_bytes_upper"] for o in elig),
             "removal_reason_counts": {}, "csv_md5": hashlib.md5(csv_out.read_bytes()).hexdigest(),
             "cache_md5": hashlib.md5(CACHE.read_bytes()).hexdigest()}
    if extra:
        stats["with_suites"] = [EXTRA_SUITES[e] for e in extra]
        stats["cache_extra_md5"] = hashlib.md5(CACHE_X.read_bytes()).hexdigest()
        stats["eligible_by_task_binary_reg"] = {"binary": sum(1 for o in elig if o["task"] == "clf" and o["classes"] == 2),
                                               "multiclass": sum(1 for o in elig if o["task"] == "clf" and o["classes"] != 2),
                                               "reg": sum(1 for o in elig if o["task"] == "reg")}
    for o in out:
        k = o["removal_reason"].split(":")[0] if o["removal_reason"] else "eligible"
        stats["removal_reason_counts"][k] = stats["removal_reason_counts"].get(k, 0) + 1
    stats_out.write_text(json.dumps(stats, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def final_stage(recs, c, counts, same_source_v2, pref):
    """FINAL list. Input: v2 records after v1/v2 filters. Steps are applied in the order below; each excluded row keeps the
    reason of the FIRST step that removes it, and the count of rows removed at each step is logged."""
    cx = json.loads(CACHE_F.read_text(encoding="utf-8")) if CACHE_F.exists() else {"data": {}, "desc": {}}
    used = used_ids()
    # metadata for used ids that are not in the cache (OpenML JSON only, no data file)
    need = sorted(i for i in used if str(i) not in c["data"] and str(i) not in cx["data"])
    for i in need:
        try:
            d = get(f"{API}/data/{i}")["data_set_description"]
            cx["data"][str(i)] = {k: d.get(k, "") for k in KEEP_FIELDS}
        except Exception as e:  # noqa
            cx["data"][str(i)] = {"name": "", "original_data_url": "", "licence": "", "error": str(e)[:80]}
    in_scope = [i for i, r in recs.items() if r["suites"] and not r["reason"] and (r["task"] == "reg" or r["classes"] == 2)]
    for i in sorted(in_scope):
        if str(i) not in cx["desc"]:
            cx["desc"][str(i)] = get(f"{API}/data/{i}")["data_set_description"].get("description", "") or ""
    CACHE_F.write_text(json.dumps(cx, sort_keys=True, indent=0), encoding="utf-8")

    def meta(i):
        d = c["data"].get(str(i)) or cx["data"].get(str(i)) or {}
        return {"norm": norm_name(d.get("name", "")), "url": norm_url(d.get("original_data_url", ""))}

    def same(i, j):
        a, b = meta(i), meta(j)
        ua, ub = a["url"], b["url"]
        generic = ua in GENERIC_URLS or ub in GENERIC_URLS
        return bool((a["norm"] and a["norm"] == b["norm"]) or (ua and ua == ub and not generic)
                    or any({x, y} == {i, j} for x, y, _ in NEAR_ALIAS) or ALIAS.get(i) == j or ALIAS.get(j) == i)

    steps = []
    def step(name, n_in, removed):
        steps.append({"step": name, "in": n_in, "removed": removed, "out": n_in - removed})

    pool = [i for i in sorted(recs) if recs[i]["suites"]]
    for i in pool:
        recs[i]["final"] = recs[i]["reason"]            # reason carried over from v1/v2 filters
        recs[i]["flags"] = []
    v2_eligible = [i for i in pool if not recs[i]["final"]]
    n0 = len(v2_eligible)
    # S0 scope
    k = 0
    for i in v2_eligible:
        r = recs[i]
        if not (r["task"] == "reg" or r["classes"] == 2):
            r["final"] = "scope:multiclass"; k += 1
    cur = [i for i in pool if not recs[i]["final"]]
    step("S0 v2 eligible, scope binary classification + regression", n0, k)
    # S1 previously used by the project
    n = len(cur); k = 0
    for i in cur:
        if i in used:
            recs[i]["final"] = "previously_used_by_project:" + "+".join(sorted(used[i])); k += 1
    step("S1 previously_used_by_project (id in data/manifest.jsonl, runs/*/config*.json, contexts_index.csv or runs file names)", n, k)
    cur = [i for i in pool if not recs[i]["final"]]
    # S2 same source / alias of a used id (used ids that are not in the pool are checked through their OpenML metadata)
    n = len(cur); k = 0
    for i in cur:
        hits = sorted(j for j in used if j != i and same(i, j))
        if hits:
            recs[i]["final"] = "same_source_as_previously_used:" + "/".join(map(str, hits)); k += 1
    step("S2 same source or alias as a previously used id", n, k)
    cur = [i for i in pool if not recs[i]["final"]]
    # S3 boston
    n = len(cur); k = 0
    for i in cur:
        if i in EXCLUDE_IDS_ETHICS:
            recs[i]["final"] = "controller_excluded:" + EXCLUDE_IDS_ETHICS[i]; k += 1
    step("S3 OpenML 531 (boston) excluded by id", n, k)
    cur = [i for i in pool if not recs[i]["final"]]
    # S4 ethical-use flag in the OpenML description
    n = len(cur); k = 0
    for i in cur:
        m = re.search(ETHICS_RE, cx["desc"].get(str(i), ""), re.I)
        if m:
            recs[i]["final"] = "ethical_use_flag:" + m.group(0).lower(); k += 1
    step("S4 ethical-use concern in the OpenML description (regex %r)" % ETHICS_RE, n, k)
    cur = [i for i in pool if not recs[i]["final"]]
    # S5 licence
    n = len(cur); k = 0
    for i in cur:
        if (recs[i]["licence"] or "").strip().lower() in LICENCE_UNKNOWN:
            recs[i]["final"] = "licence_unknown:" + (recs[i]["licence"] or "(missing)"); k += 1
    step("S5 licence missing / NA / unknown", n, k)
    cur = [i for i in pool if not recs[i]["final"]]
    # S6 near-source clusters inside the pool, greedy by precedence (TabArena > CC18/CTR23 > AMLB > lowest id)
    n = len(cur); k = 0
    order = sorted(cur, key=pref)
    kept = []
    for i in order:
        hit = next((j for j in kept if same(i, j) or (i in HOUSING_FAMILY and j in HOUSING_FAMILY)), None)
        if hit is None:
            kept.append(i)
        else:
            recs[i]["final"] = f"near_source_of:{hit}"; k += 1
    step("S6 near-source cluster inside the pool (keep best precedence; greedy, not transitive)", n, k)
    fin = [i for i in pool if not recs[i]["final"]]
    # outputs
    out = []
    for i in pool:
        r = recs[i]
        out.append({"id": i, "name": r["name"], "source": r["url"] or "(none on OpenML)", "n": r["n"], "p": r["p"],
                    "task": r["task"], "suite": "+".join(r["suites"]), "removal_reason": r["final"],
                    "classes": r["classes"] if r["task"] == "clf" else "", "licence": r["licence"],
                    "est_raw_bytes_upper": r["n"] * (r["p"] + 1) * 8})
    with CSV_OUT_F.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    md5 = hashlib.md5(CSV_OUT_F.read_bytes()).hexdigest()
    MD5_OUT_F.write_text(f"{md5}  {CSV_OUT_F.name}\n", encoding="utf-8")
    elig = [o for o in out if not o["removal_reason"]]
    stats = {"counts_before": counts, "steps": steps, "final_pool": len(elig),
             "final_by_task": {"binary": sum(1 for o in elig if o["task"] == "clf"), "reg": sum(1 for o in elig if o["task"] == "reg")},
             "expected_K_at_25pct": len(elig) * 0.25,
             "final_est_raw_bytes_upper": sum(o["est_raw_bytes_upper"] for o in elig),
             "used_ids_total": len(used), "used_ids": {str(k): sorted(v) for k, v in sorted(used.items())},
             "csv_md5": md5, "cache_md5": hashlib.md5(CACHE.read_bytes()).hexdigest(),
             "cache_extra_md5": hashlib.md5(CACHE_X.read_bytes()).hexdigest(),
             "cache_final_md5": hashlib.md5(CACHE_F.read_bytes()).hexdigest(),
             "removal_reason_counts": {}}
    for o in out:
        kk = o["removal_reason"].split(":")[0] if o["removal_reason"] else "eligible"
        stats["removal_reason_counts"][kk] = stats["removal_reason_counts"].get(kk, 0) + 1
    STATS_OUT_F.write_text(json.dumps(stats, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "used_ids"}, indent=1))


if __name__ == "__main__":
    main()

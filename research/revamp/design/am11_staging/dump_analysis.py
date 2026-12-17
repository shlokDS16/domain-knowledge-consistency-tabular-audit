"""AM-11 helper: compute analysis.json and secondary.json contents IN MEMORY from a run directory (read-only; writes only to --out).
Same calls as analyze_main.main / analyze_secondary.main, minus the writes into the run directory.
    python dump_analysis.py --run runs/C02-main --out <dir>     (sys.path decides which analyze_main.py is used: frozen or staged)"""
import argparse, csv, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--main", required=True)
ap.add_argument("--stage", default="")
a = ap.parse_args()
if a.stage:
    sys.path.insert(0, a.stage)
sys.path.insert(0, a.main) if a.stage == "" else sys.path.insert(1, a.main)
import analyze_main as AM
import analyze_secondary as SEC
from roster import load_config, tier_a_tables

cfg = load_config(str(Path(a.main) / "main_config.json"))
root = Path(a.main).parents[2]
df = AM.load_rows(a.run)
cls = dict(tier_a_tables(cfg))
sf = Path(cfg["sign_file"]) if Path(cfg["sign_file"]).is_absolute() else root / cfg["sign_file"]
sign_rows = list(csv.DictReader(open(sf, encoding="utf-8"))) if sf.is_file() else []
data = AM.build_data(df, a.run, cfg, sign_rows)
tmf = root / cfg.get("table_meta_file", "")
capped = json.loads(tmf.read_text(encoding="utf-8")).get("capped_tables") if tmf.is_file() else None
res = AM.analyze(data, dict(class_of=cls, terms_restricted=["46929", "42192", "46932"], capped=capped))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
(out / "ANALYSIS.md").write_text(AM.to_markdown(res), encoding="utf-8")
df2 = SEC.AM.load_rows(a.run); df2["table"] = df2.table.astype(str)
data2 = SEC.AM.build_data(df2, a.run, cfg, sign_rows)
tm = json.loads(tmf.read_text(encoding="utf-8")).get("table_meta", {}) if tmf.is_file() else {}
task_of = {str(t): m.get("task") for t, m in tm.items()}
simp = Path(a.run) / "results" / "SIM__s0__e7_sim.json"
sim_rows = json.loads(simp.read_text(encoding="utf-8")).get("rows") if simp.is_file() else None
sres = SEC.clean(SEC.compute(df2, cfg, data2, a.run, sim_rows, task_of))
(out / "secondary.json").write_text(json.dumps(sres, indent=1), encoding="utf-8")
(out / "SECONDARY.md").write_text(SEC.to_markdown(sres), encoding="utf-8")
print("ok", AM.__file__)

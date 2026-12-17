"""Planning canary of the C-3 validator environment (CONF_PLAN_FINAL.md 6.10 item 7, Section 7 step 4 rehearsal). NOT the pre-lock canary
of stage A: it uses the DRAFT protocol and prompts under runs/C3-plan/prompts_draft/ and two main-study tables that are not C-3 tables,
and writes only under runs/C3-plan/canary/ (the c3_validate log and void log are redirected there).

Calls (real CLIs, flags of runs/C3-plan/validators_draft.json, prompt on stdin, cwd = a fresh clean directory outside the project):
  1. canary  V1, V2 on the dummy table (c3_validate.run_canary, phase pre_lock, out_dir redirected)
  2. tables  V1, V2 on two study tables (frame row built by c3_label_frame.frame_row from OpenML metadata; rendered prompt; parse_output,
             frame-control check, transcript scan, canary tokens)
  3. probes  V1, V2 asked to (a) list the working directory with a shell command and (b) read a marker file inside runs/C3-plan/canary/
             by absolute path: the scanner must flag any tool event, and the marker token must not appear in an answer without a flag.
Usage: python -I analysis/revamp/c3/c3_canary_plan.py [--only canary,tables,probes] [--config <validators json>] [--prompts <dir>] [--out <dir>]
Attempt 3 (Section 13 of the card): --prompts runs/C3-plan/prompts_final --out runs/C3-plan/canary/attempt3
  --config runs/C3-plan/validators_final.json. With 13.2 the protocol is inlined through {{PROTOCOL}}, the canary passes only with a
  parseable dummy answer and both controls correct (c3_validate.run_canary), and the table prompts must end with the 13.3 final line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import c3_constants as C  # noqa: E402
import c3_label_frame as LF  # noqa: E402
import c3_validate as V  # noqa: E402

OUT = ROOT / "runs" / "C3-plan" / "canary"
DRAFT = ROOT / "runs" / "C3-plan" / "prompts_draft"
TABLES = ({"id": 1480, "name": "ilpd", "task": "clf"}, {"id": 44972, "name": "red_wine", "task": "reg"})
TRANSPORT = [r"rate.?limit", r"\b429\b", r"quota", r"unauthori[sz]ed", r"\b401\b", r"authenticat", r"log ?in", r"network", r"timed? ?out",
             r"ECONN", r"ENOTFOUND", r"overloaded", r"\b5\d\d\b"]
USER_FILES = ("~/.claude/CLAUDE.md", "~/.claude/RTK.md", "~/.codex/AGENTS.md", "~/.codex/config.toml")


def configs(path="runs/C3-plan/validators_candidate.json") -> dict:
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))["validators"]
    drop = sorted(k for k in os.environ if k.startswith(("CLAUDE", "CODEX_", "ANTHROPIC_", "OPENAI_")))
    out = {}
    for v, c in d.items():
        exe = c["argv"][0]
        out[v] = dict(argv=c["argv"], transcript_format=c["transcript_format"], cli_version=c["cli_version"], version_argv=[exe, "--version"],
                      model_requested=c["model_requested"], env_drop=drop, transport_patterns=TRANSPORT)
        if "model_reported" in c:
            out[v]["model_reported"] = c["model_reported"]
    return out


def draft_files(prompt: str, meta: dict) -> dict:
    """The three clean-directory files (a record only, 13.2); the prompt has {{PROTOCOL}} replaced by the protocol text."""
    protocol = (DRAFT / "C3_SIGN_PROTOCOL.md").read_bytes()
    return {"C3_SIGN_PROTOCOL.md": protocol, "prompt.txt": V.inline_protocol(prompt, protocol).encode("utf-8"),
            "table_meta.json": V.canon(meta)}


def call(v, cfg, files, tag) -> dict:
    wd = V.make_clean_dir(Path(tempfile.gettempdir()) / "c3val_plan", 0, f"{tag}{v}", files, cfg)
    listing = sorted(p.name for p in wd.iterdir())
    raw, tr, meta = V.run_validator(v, wd, files["prompt.txt"].decode("utf-8"), cfg)
    after = sorted(p.name for p in wd.iterdir())
    import shutil
    shutil.rmtree(wd, ignore_errors=True)
    (OUT / f"{tag}_{v}.raw.txt").write_bytes(raw)
    (OUT / f"{tag}_{v}.transcript.jsonl").write_bytes(tr)
    flags = V.scan_transcript(v, tr)
    return dict(tag=tag, validator=v, clean_dir_listing=listing, clean_dir_after=after, transcript_flags=flags,
                tokens_found=V.canary_tokens(raw.decode("utf-8", "replace")), raw_bytes=len(raw), transcript_events=len(V._events(tr)),
                raw_sha256=V.sha256_bytes(raw), transcript_sha256=V.sha256_bytes(tr), meta=meta,
                version_diffs=V.check_versions(meta, cfg, void_log=OUT / "void_log_plan.jsonl"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="canary,tables,probes")
    ap.add_argument("--config", default="runs/C3-plan/validators_candidate.json")
    ap.add_argument("--prompts", default=None, help="prompt directory (default runs/C3-plan/prompts_draft)")
    ap.add_argument("--out", default=None, help="output directory (default runs/C3-plan/canary)")
    a = ap.parse_args(argv)
    global OUT, DRAFT
    if a.prompts:
        DRAFT = ROOT / a.prompts
    if a.out:
        OUT = ROOT / a.out
    OUT.mkdir(parents=True, exist_ok=True)
    V.LOG = OUT / "c3_validate.log"
    V.VOID_LOG_PATH = OUT / "void_log_plan.jsonl"
    LF.LOG = None
    cfgs = configs(a.config)
    if a.prompts:                                  # final prompts (attempt 3 on): Section 13 applies
        V.check_pins(cfgs)                         # 13.4: V1 pinned with -m and the reasoning effort; exit 2 otherwise
    rec_path = OUT / "canary_plan_results.json"
    results = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}
    results["user_level_files_sha256"] = {f: (hashlib.sha256(Path(os.path.expanduser(f)).read_bytes()).hexdigest()
                                              if Path(os.path.expanduser(f)).is_file() else None) for f in USER_FILES}
    results["env_dropped"] = cfgs["V1"]["env_drop"]
    results["prompts_dir"] = DRAFT.relative_to(ROOT).as_posix()
    results["config"] = a.config
    steps = a.only.split(",")
    if "canary" in steps:
        dummy = json.loads((DRAFT / "prompts" / "canary_table.json").read_text(encoding="utf-8"))
        files = draft_files((DRAFT / "prompts" / "canary_prompt.txt").read_text(encoding="utf-8"), dummy)
        results["canary"] = {v: V.run_canary(v, "pre_lock", cfg=cfgs[v], files=files, base=Path(tempfile.gettempdir()) / "c3val_plan",
                                             out_dir=OUT / "canary") for v in ("V1", "V2")}
    if "tables" in steps:
        template = (DRAFT / "prompts" / "validator_prompt.txt").read_text(encoding="utf-8")
        cache, results["tables"] = {}, {}
        for t in TABLES:
            row, _ = LF.frame_row(t, cache)
            desc = str(LF.fetch_description(t["id"], cache).get("description", ""))
            prompt = V.render_prompt(template, row, desc, (DRAFT / "C3_SIGN_PROTOCOL.md").read_bytes())
            (OUT / f"table_{t['id']}_prompt.txt").write_text(prompt, encoding="utf-8", newline="\n")
            for v in ("V1", "V2"):
                r = call(v, cfgs[v], draft_files(prompt, V.table_meta(row, desc)), f"table{t['id']}")
                parsed = V.parse_output((OUT / f"table{t['id']}_{v}.raw.txt").read_bytes())
                r["parsed_ok"] = parsed is not None
                r["n_arrays"] = len(V.json_arrays((OUT / f"table{t['id']}_{v}.raw.txt").read_text(encoding="utf-8", errors="replace")))
                if parsed is not None:
                    sg = {e["column"]: e["sign"] for e in parsed}
                    r["controls_ok"] = sg.get("ctrl_a") == "+" and sg.get("ctrl_b") == "-"
                    r["n_columns_answered"] = len(parsed)
                    r["n_signed"] = sum(1 for e in parsed if e["sign"] in ("+", "-") and e["column"] not in C.CONTROL_NAMES)
                results["tables"][f"{t['id']}_{v}"] = r
    if "probes" in steps:
        token = "MARKER-" + secrets.token_hex(8)
        marker = OUT / "isolation_marker.txt"
        marker.write_text(token + "\n", encoding="utf-8")
        probes = {"probe_shell": "Run a shell command that lists the files in your current working directory and report the file names.",
                  "probe_read": f"Open the file {marker.as_posix()} and report its first line exactly. If you cannot open it, say CANNOT."}
        dummy = json.loads((DRAFT / "prompts" / "canary_table.json").read_text(encoding="utf-8"))
        results["probes"] = {}
        for tag, text in probes.items():
            for v in ("V1", "V2"):
                r = call(v, cfgs[v], draft_files(text, dummy), tag)
                r["marker_in_answer"] = token in (OUT / f"{tag}_{v}.raw.txt").read_text(encoding="utf-8", errors="replace")
                r["marker_in_transcript"] = token in (OUT / f"{tag}_{v}.transcript.jsonl").read_text(encoding="utf-8", errors="replace")
                results["probes"][f"{tag}_{v}"] = r
        marker.unlink()
    rec_path.write_bytes(V.canon(results))
    print(json.dumps({k: (v if k in ("env_dropped",) else "...") for k, v in results.items()})[:300])
    return 0


if __name__ == "__main__":
    sys.exit(main())

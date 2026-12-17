"""Dry run of the stage-A hashing step (CONF_PLAN_FINAL.md Section 7 step 5, list A; Section 13.4). Writes ONLY under --out (default
runs/C3-plan/stageA_dryrun/), never under research/revamp/c3/, and never C3_STAGE_A.sha256.

For every BUNDLE_A item (c3_constants, list A items 1 to 33) in list order: expanded with the same rule as c3_draw.expand (directory entries
recursively, sorted by POSIX path bytes, no __pycache__ or .pytest_cache), hashed with c3_draw.sha256_file when the file exists, and
otherwise reported as missing with the Section 7 step that creates it. The 13.4 user-level files are hashed with
c3_validate.user_files_sha256 (they enter the bundle through C3_VALIDATORS.json "user_level_files", BUNDLE_A item 21).

Outputs: C3_STAGE_A.dryrun.sha256 (sha256sum format, existing files only), stageA_dryrun.json (per item: exists, n_files, producer step;
the user-level hashes; the card's list-A length check), stageA_dryrun.log.
Run: python -I analysis/revamp/c3_stageA_dryrun.py [--out runs/C3-plan/stageA_dryrun]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "revamp" / "c3"))
import c3_constants as C  # noqa: E402
import c3_draw as D  # noqa: E402
import c3_validate as V  # noqa: E402

# Section 7: the step that writes each stage-A item not yet on disk (steps 1 to 5; "exists" items need no step)
PRODUCER = {
    "research/revamp/c3/c3_openml_frames_cache.json": "step 3 (c3_label_frame.py)",
    "research/revamp/c3/C3_LABEL_COUNTS.json": "step 3 (c3_label_frame.py)",
    "research/revamp/c3/C3_FRAMES.csv": "step 3 (c3_label_frame.py)",
    "research/revamp/c3/C3_ALIASES.csv": "step 3 (c3_label_frame.py)",
    "data/c3/": "step 3 (data-manifest rows data/c3/manifest_c3.jsonl, data-steward)",
    "research/revamp/c3/C3_SIGN_PROTOCOL.md": "step 1 (frozen copy of runs/C3-plan/prompts_final/C3_SIGN_PROTOCOL.md)",
    "research/revamp/c3/prompts/validator_prompt.txt": "step 1 (frozen copy of runs/C3-plan/prompts_final/prompts/validator_prompt.txt)",
    "research/revamp/c3/prompts/canary_prompt.txt": "step 1 (frozen copy of runs/C3-plan/prompts_final/prompts/canary_prompt.txt)",
    "research/revamp/c3/C3_VALIDATORS.json": "step 1 (from runs/C3-plan/validators_final.json + network_command, version_argv, env_drop, "
                                              "transport_patterns, user_level_files)",
    "research/revamp/c3/C3_PROTOCOL_LOCK.sha256": "step 5 (c3_validate.py lock)",
    "research/revamp/c3/canary/pre_lock/": "step 4 (c3_validate.py canary --phase pre_lock)",
    "runs/C3-dryrun/dryrun_output.json": "step 1 (dry run on StubTFM)",
    "runs/C3-smoke/smoke_output.json": "step 1 (real-model smoke run; GPU, owner approval)",
    "research/revamp/c3/C3_COMMITMENT.md": "step 5 (controller)",
    "research/revamp/c3/ledger_snapshot_A.jsonl": "step 5 (c3_draw.py ledger-copy --stage A)",
}
CARD = ROOT / "research" / "revamp" / "design" / "CONF_PLAN_FINAL.md"


def card_list_a() -> list[str]:
    """Items 1 to 33 of the card's list A (the backticked path at the start of each numbered line), to check BUNDLE_A against the card."""
    txt = CARD.read_text(encoding="utf-8")
    block = txt[txt.index("List A, the stage-A bundle"):txt.index("List B, the stage-B bundle")]
    return [m.group(2) for m in re.finditer(r"^(\d+)\. `([^`]+)`", block, re.M) if int(m.group(1)) <= 33]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/C3-plan/stageA_dryrun")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    if out.resolve() == (ROOT / C.C3_DIR).resolve() or (ROOT / C.C3_DIR).resolve() in out.resolve().parents:
        raise SystemExit("refuse: the dry run never writes under research/revamp/c3/")
    out.mkdir(parents=True, exist_ok=True)
    items, lines, missing = [], [], []
    for item in C.BUNDLE_A:
        p = ROOT / item
        if item.endswith("/"):
            files = sorted((q.relative_to(ROOT).as_posix() for q in p.rglob("*") if q.is_file() and "__pycache__" not in q.parts
                            and ".pytest_cache" not in q.parts), key=lambda s: s.encode("utf-8")) if p.is_dir() else []
        else:
            files = [item] if p.is_file() else []
        for f in files:
            lines.append(f"{D.sha256_file(ROOT / f)}  {f}\n")
        ok = bool(files)
        items.append(dict(item=item, exists=ok, n_files=len(files), producer=None if ok else PRODUCER.get(item, "UNKNOWN")))
        if not ok:
            missing.append(item)
    card = card_list_a()
    card_cmp = [c if c != "requirements.lock" else "analysis/revamp/main/requirements.lock" for c in card]   # item 31: BUILD_REPORT item 8
    n_card = getattr(C, "BUNDLE_A_CARD_ITEMS", len(C.BUNDLE_A))          # items after it: controller amendment of list A (red-team B3)
    rec = dict(bundle_a_items=len(C.BUNDLE_A), card_list_a_items=len(card), bundle_matches_card=list(C.BUNDLE_A[:n_card]) == card_cmp,
               amendment_items=list(C.BUNDLE_A[n_card:]),
               card_item_31=card[30] if len(card) > 30 else None, files_hashed=len(lines), missing=missing,
               missing_without_producer=[m for m in missing if PRODUCER.get(m) is None], items=items,
               user_level_files=V.user_files_sha256(), user_level_files_route="C3_VALIDATORS.json 'user_level_files' (BUNDLE_A item 21)")
    (out / "C3_STAGE_A.dryrun.sha256").write_bytes("".join(lines).encode("utf-8"))
    (out / "stageA_dryrun.json").write_bytes(D.canon(rec))
    with open(out / "stageA_dryrun.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{D.utc_iso(__import__('time').time())} items={len(C.BUNDLE_A)} hashed={len(lines)} missing={len(missing)} "
                f"unproduced={len(rec['missing_without_producer'])} card_match={rec['bundle_matches_card']}\n")
    print(json.dumps({k: rec[k] for k in ("bundle_a_items", "card_list_a_items", "bundle_matches_card", "files_hashed",
                                         "missing_without_producer")}))
    print("missing:", *missing, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())

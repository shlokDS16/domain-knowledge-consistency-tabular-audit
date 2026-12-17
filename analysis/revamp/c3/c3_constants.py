"""C-3 constants (CONF_PLAN_FINAL.md Section 4 and Section 10.2, with the deltas D2 and E2 of 10.0). Module-level constants only, no function.

The frozen analysis/revamp/main/constants.py (HOLM_K = 3) is not edited and is not read for C-3 family settings; C-3 reads this file.
"""
import math

# ---------------------------------------------------------------------------------------------------- Section 4 (family and bars)
HOLM_K_C3 = 4
ALPHA_C3 = 0.05
VPR_ANCHOR = 0.05
SEPI_DFR = 0.01
BAR_4B = math.log(1.02)
BAR_4A = math.log(1.01)
H4C_TEST = "sign_zeros_not_favourable"
S5_REPORT_BAR = 0.005
SHARE_SUPPORT = 0.60
SHARE_REFUTE = 0.40
K_MIN_EVAL = 7
K_CAP = 20
K_DECIDER = 12                      # E1 and E2 routes (Section 3): at least 12 tables
POOL_N = 51
GPU_CEILING_H = 20
DRAND_OFFSET_S = 86400
OTS_MARGIN_S = 7200
MAX_SIGNED_FEATURES = 4
MIN_DISTINCT = 6
CI_TWO_SIDED = 0.95
P_TOL = 1e-15                       # STAT_SIGNOFF_C3_v4 S2: reject when p <= w x alpha + P_TOL; also the attainability comparison (S4)
DIFF_DECIMALS = 12                  # D2 (statistician code check): x - bar rounded to 12 decimals before zero and tie detection in
                                    # p_primary; the card fixes no difference tolerance (P_TOL / GRAPH_TOL 1e-15 compare p-values only)
P_NOT_EVALUABLE = 1.0               # S2: a NOT EVALUABLE node enters the graph with p = 1.0

# ---------------------------------------------------------------------------------------------------- 6.5.2 graph
NODES = ("H1", "H2", "H3", "H4b", "H4a", "H4c")
GRAPH_W = {"H1": 0.25, "H2": 0.25, "H3": 0.25, "H4b": 0.25, "H4a": 0.0, "H4c": 0.0}
GRAPH_G = {
    "H1": {"H1": 0.0, "H2": 1 / 3, "H3": 1 / 3, "H4b": 1 / 3, "H4a": 0.0, "H4c": 0.0},
    "H2": {"H1": 1 / 3, "H2": 0.0, "H3": 1 / 3, "H4b": 1 / 3, "H4a": 0.0, "H4c": 0.0},
    "H3": {"H1": 1 / 3, "H2": 1 / 3, "H3": 0.0, "H4b": 1 / 3, "H4a": 0.0, "H4c": 0.0},
    "H4b": {"H1": 0.0, "H2": 0.0, "H3": 0.0, "H4b": 0.0, "H4a": 1.0, "H4c": 0.0},
    "H4a": {"H1": 1 / 6, "H2": 1 / 6, "H3": 1 / 6, "H4b": 0.0, "H4a": 0.0, "H4c": 0.5},
    "H4c": {"H1": 1 / 3, "H2": 1 / 3, "H3": 1 / 3, "H4b": 0.0, "H4a": 0.0, "H4c": 0.0},
}

# ---------------------------------------------------------------------------------------------------- 6.10 items 7 and 8
# 6.10 item 8 (v5 ruling 4), listed in full: whole words or fixed phrases, no stems (D2)
DIRECTION_LEXICON = (
    "increase", "increases", "increased", "increasing", "increment", "decrease", "decreases", "decreased", "decreasing", "decline",
    "declines", "declined", "declining", "rise", "rises", "rose", "risen", "rising", "fall", "falls", "fell", "fallen", "falling", "drop",
    "drops", "dropped", "grow", "grows", "grew", "growing", "reduce", "reduces", "reduced", "reducing", "reduction", "raise", "raises",
    "raised", "raising", "elevated", "elevation", "exceed", "exceeds", "exceeding", "above", "below", "high", "higher", "highest", "low",
    "lower", "lowers", "lowered", "lowest", "greater", "greatest", "larger", "largest", "smaller", "smallest", "more", "less", "fewer",
    "worse", "worsen", "worsens", "worsened", "better", "improve", "improves", "improved", "improvement", "positively", "negatively",
    "positive association", "negative association", "positive correlation", "negative correlation", "positive relationship",
    "negative relationship", "positive effect", "negative effect", "inverse", "inversely", "proportional", "proportionally", "monotone",
    "monotonic", "monotonically", "risk factor", "protective", "protects")
ALIAS_MAX_WORDS = 8
ALIAS_MIN_CHARS = 2
ALIAS_A4_MIN_CHARS = 3
ALIAS_RULES = ("A1", "A2", "A3", "A4")
CANARY_TOKENS = ("PRP4", "C-3", "C02", "monoton", "foundation model", "TabPFN", "TabICL", "sign file", "violation", "proctor")
CONTROL_NAMES = ("ctrl_a", "ctrl_b")
CONTROL_TEXT = {
    "clf": ("a score constructed so that higher values mean that class {pos} is more likely",
            "a score constructed so that higher values mean that class {pos} is less likely"),
    "reg": ("a score constructed so that higher values mean higher {target}",      # 13.1 (controller amendment after the canary)
            "a score constructed so that higher values mean lower {target}"),
}
CONTROL_EXPECTED = {"ctrl_a": "+", "ctrl_b": "-"}
FRAME_SENTENCE = {
    "clf": "positive class = {pos}; give the direction of the effect of each feature on the probability of this class",
    "reg": "target = {target}; give the direction of the effect on the target",
}
PROMPT_FINAL_LINE = "Output only the JSON array, with nothing before or after it."   # 13.3: the last line of every validator prompt
PROTOCOL_PLACEHOLDER = "{{PROTOCOL}}"   # 13.2: the protocol text goes inline in the stdin prompt (the clean-directory files are a record only)
SIGN_VALUES = ("+", "-", "none")
SOURCE_CLASSES = ("D", "B")
REJECTION_REASONS = ("no eligible column", "infeasible minority", "frame control failed", "validator output void (tool use or malformed)",
                     "no agreeing sign", "source unavailable", "passage check failed")
FEASIBLE_MIN_ROWS = 25
ROW_CAP = 3000
VALIDATORS = ("V1", "V2")
VALIDATOR_TIMEOUT_S = 900
# 13.4: V1 (Codex) pinned with -m and the reasoning effort of ~/.codex/config.toml (read 2026-12-10: model_reasoning_effort = "medium");
# --ignore-user-config keeps config.toml out, so the effort is passed as -c. Codex reports no model id: model_reported stays empty for V1.
V1_MODEL = "gpt-6-luna"
V1_REASONING_EFFORT = "medium"
CODEX_CONFIG = "~/.codex/config.toml"
# 13.4: user-level files whose SHA-256 goes into the stage-A bundle (recorded in C3_VALIDATORS.json "user_level_files", BUNDLE_A item 21)
USER_LEVEL_FILES = ("~/.codex/AGENTS.md", "~/.codex/config.toml", "~/.claude/CLAUDE.md", "~/.claude/RTK.md")
FETCH_ATTEMPTS_S = (0, 60, 600)
FETCH_USER_AGENT = "PRP4-C3-source-fetch/1.0 (research runner)"   # one fixed string, no personal data (6.10 item 8)
NETWORK_WAIT_S = 300
TRANSPORT_WAITS_S = (60, 600, 3600)                                 # the last repeats without limit (6.10 item 4)
QUIET_WINDOW_IST = ("22:30", "01:00")
IST_OFFSET_S = 19800
OPENML_API = "https://www.openml.org/api/v1/json"
PROTOCOL_FILES = (                  # 6.10 item 4: the eleven files of C3_PROTOCOL_LOCK.sha256
    "research/revamp/c3/C3_SIGN_PROTOCOL.md",
    "research/revamp/c3/prompts/validator_prompt.txt",
    "research/revamp/c3/prompts/canary_prompt.txt",
    "research/revamp/c3/C3_VALIDATORS.json",
    "analysis/revamp/c3/c3_label_frame.py",
    "research/revamp/c3/C3_FRAMES.csv",
    "research/revamp/c3/C3_ALIASES.csv",
    "analysis/revamp/c3/c3_validate.py",
    "analysis/revamp/c3/c3_signs.py",
    "analysis/revamp/c3/c3_constants.py",
    "research/revamp/design/c3_eligibility_final.csv",
)

# ---------------------------------------------------------------------------------------------------- 8 R3 (Section 10.2 list, verbatim)
RECOMMEND_PATTERNS = (r"recommend", r"should use", r"may use", r"we suggest", r"suggest(s|ed)? (using|that)", r"default", r"prefer",
                      r"instead of", r"replace", r"better than", r"outperform", r"advis")
RECOMMEND_WINDOW_WORDS = 25
CONVENTION_WORDING = "a convention borrowed by analogy from the project's price vocabulary, not a use-derived threshold"
CROSS_FAMILY_SENTENCE = ("C-3 controls its familywise error rate at 0.05; the main family controls its own at 0.05; "
                         "across both families the union bound is 0.10.")

# ---------------------------------------------------------------------------------------------------- 6.10 items 9 to 11
OTS_CALENDARS = ("https://a.pool.opentimestamps.org", "https://b.pool.opentimestamps.org", "https://finney.calendar.eternitywall.com")
# red-team N1: the Bitcoin block header (Merkle root) behind an attestation is read from two independent public explorers (Esplora API:
# /block-height/<h> then /block/<hash>); both must agree. A proof counts as confirmed only if it chains to that root.
BTC_EXPLORERS = ("https://blockstream.info/api", "https://mempool.space/api")
# Read from opentimestamps-client 0.8.0 (otsclient/cmds.py remote_calendar) and python-opentimestamps 0.5.0
# (opentimestamps/calendar.py RemoteCalendar.submit): POST urljoin(url, 'digest'), body = the raw 32-byte digest,
# headers Accept and User-Agent below; urllib adds Content-Type application/x-www-form-urlencoded to a POST with a body.
OTS_ENDPOINT = "digest"
OTS_HEADERS = {"Accept": "application/vnd.opentimestamps.v1", "User-Agent": "OpenTimestamps-Client/0.8.0"}
OTS_MAX_RESPONSE = 10000
OTS_MIN_SUCCESS = 2
OTS_TIMEOUT_S = 30
OTS_HEADER_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_MAJOR_VERSION = 1
OTS_OP_SHA256 = b"\x08"
DRAND_DEFAULT = {"api": "https://api.drand.sh", "chain_hash": "8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce",
                 "genesis": 1595431050, "period": 30}
DRAW_CAP = 20

# ---------------------------------------------------------------------------------------------------- 6.10 item 9, 10, 11 (D2, E2)
CLOCK_WARN_S = 300
CONFIRM_INTERVAL_S = 3600           # FINAL: the terminal attempt is the first named-network check at or after R*'s publication time (6.10 item 9)
DRAND_FETCH_INTERVAL_S = 600
DRAND_FALLBACK_S = 259200
GRAPH_TOL = 1e-15
LEDGER_CHAIN_KEY = "prev_ledger_sha256"
STAGE_LABELS = {"A": "C3-STAGE-A", "B": "C3-STAGE-B"}
AMEND_LABEL = "C3-AM-{n}"
DATA_PRE = "data/c3/"
DATA_RUN = "data/c3_run/"
N_POOL_DONE = 51

# ---------------------------------------------------------------------------------------------------- R-C2 run-code amendments and sealed outputs (E2)
RUN_CODE = ("analysis/revamp/c3/run_c3.py", "analysis/revamp/c3/c3_launcher.py")
MAX_RUN_AMENDMENTS = 3
AMEND_MAX_LINES = 20
COUNTERSIGN_ROLES = ("statistician", "red-team")
# every key and array name of the sealed files of 10.5 (w1_curves.npz, w4_curves.npz, w3.json, w3_outer_preds.npz, floors, checkpoints) plus the
# derived outcome names; matched as whole tokens. Indexed array names are matched through OUTCOME_KEY_PATTERNS.
OUTCOME_KEYS = ("w1_curves", "w4_curves", "w3_outer_preds", "outer_losses", "inner_losses", "outer_n", "rule", "oracle", "ytrain", "own",
                "floor_abs_p99", "floor_rel_p99", "vpr", "dfr", "s5", "s6", "s6j", "regret", "d_A2", "d_G", "price", "metric", "pred", "loss",
                "losses", "value", "curves")
OUTCOME_KEY_PATTERNS = (r"(A3_)?f\d+_k\d+_(x|F|own|y)", r"k\d+_(A1|A2|y|ytrain)")
RULE_FIELDS = ("rule", "oracle")    # per-fold keys of w3.json: rule = {R (the rule's choice), G (the best tree configuration)}; oracle = argmin outer
ALLOWED_SEALED_PURPOSES = ("resume", "identity", "analysis", "retire")   # 12.2 X2 adds retire
PRE_COMPLETE_PURPOSES = ("resume", "identity", "retire")   # 12.2: any other access entry before COMPLETE.json fails R-C2 (ii)
AMEND_DIR = "runs/C3-amend"
RETIRED_DIR = "runs/C3-main/retired"
SEALED_DIR = "runs/C3-main/sealed/"
RUN_MAIN = "runs/C3-main"

# ---------------------------------------------------------------------------------------------------- Section 7 lists A and B (D2, E1)
# Item 31 (requirements.lock): the lock that matches .venv-am17, the venv the code and tests run in (BUILD_REPORT item 8; brief 2026-12-10).
BUNDLE_A = (
    "research/revamp/design/CONF_PLAN_FINAL.md",
    "research/revamp/design/c3_eligibility_final.csv",
    "research/revamp/design/c3_eligibility_final.csv.md5",
    "research/revamp/design/c3_eligibility_final.md",
    "research/revamp/design/c3_eligibility_final_stats.json",
    "analysis/revamp/c3_build_eligibility.py",
    "research/revamp/design/c3_openml_cache.json",
    "research/revamp/design/c3_openml_cache_v2_extra.json",
    "research/revamp/design/c3_openml_cache_final_extra.json",
    "analysis/revamp/c3/",
    "tools/ledger.py",
    "tools/freeze_c02.py",
    "research/revamp/c3/c3_openml_frames_cache.json",
    "research/revamp/c3/C3_LABEL_COUNTS.json",
    "research/revamp/c3/C3_FRAMES.csv",
    "research/revamp/c3/C3_ALIASES.csv",
    "data/c3/",
    "research/revamp/c3/C3_SIGN_PROTOCOL.md",
    "research/revamp/c3/prompts/validator_prompt.txt",
    "research/revamp/c3/prompts/canary_prompt.txt",
    "research/revamp/c3/C3_VALIDATORS.json",
    "research/revamp/c3/C3_PROTOCOL_LOCK.sha256",
    "research/revamp/c3/canary/pre_lock/",
    "runs/C3-dryrun/dryrun_output.json",
    "runs/C3-smoke/smoke_output.json",
    "analysis/revamp/c3_power_v3.py",
    "runs/C3-plan/power_v3.json",
    "analysis/revamp/c3_power_v4.py",
    "runs/C3-plan/fwer_v4.json",
    "runs/C3-plan/power_v4.json",
    "analysis/revamp/main/requirements.lock",
    "research/revamp/c3/C3_COMMITMENT.md",
    "research/revamp/c3/ledger_snapshot_A.jsonl",
    # red-team B3 (controller amendment of list A, PRP4-S36, items 34 to 36): the R-C2 identity reference and the canary dummy table
    "runs/C3-dryrun/stub_w3/",
    "runs/C3-dryrun/SEALED.sha256",
    "research/revamp/c3/prompts/canary_table.json",
    # red-team N26 (second re-check, controller PRP4-S36): the deviations log, so DV1 is fixed by the stage-A commitment
    "runs/C3-plan/DEVIATIONS.md",
)
BUNDLE_A_CARD_ITEMS = 33           # items 1 to 33 are the card's list A in order; 34 to 36 the B3 amendment; 37 the deviations log (N26)
BUNDLE_B = (
    "research/revamp/c3/C3_STAGE_A.sha256",
    "research/revamp/c3/C3_RECEIPTS_A.json",
    "research/revamp/c3/C3_STAGE_A.sha256.ots",
    "research/revamp/c3/C3_PUBLIC_COPIES_A.md",
    "research/revamp/c3/canary/post_lock/",
    "research/revamp/c3/validator_raw/",
    "research/revamp/c3/sources/",
    "research/revamp/c3/C3_SIGNS.csv",
    "research/revamp/c3/C3_REJECTIONS.csv",
    "research/revamp/c3/C3_SIGN_SUMMARY.json",
    "research/revamp/c3/ledger_snapshot_B.jsonl",
    # red-team B5 (controller amendment of list B, PRP4-S36, item 12): the validation log, which records every canary attempt
    "research/revamp/c3/c3_validate.log",
)
BUNDLES = {"A": BUNDLE_A, "B": BUNDLE_B}
DRAW_LOG = "C3_DRAW_LOG.json"                  # under C3_DIR; the lab-engineer's draw (Section 7 step 14)
DRAW_LOG_CODEX = "C3_DRAW_LOG_codex.json"      # under C3_DIR; Codex's independent draw, byte-identical (red-team B8)
MANIFEST_A = "research/revamp/c3/C3_STAGE_A.sha256"
MANIFEST_B = "research/revamp/c3/C3_STAGE_B.sha256"
MANIFESTS = {"A": MANIFEST_A, "B": MANIFEST_B}
PROTOCOL_LOCK = "research/revamp/c3/C3_PROTOCOL_LOCK.sha256"
AMENDMENTS = "research/revamp/c3/C3_AMENDMENTS.jsonl"
VOID_LOG = "research/revamp/c3/C3_VOID_LOG.jsonl"
LEDGER = "research/ledgers/decisions.jsonl"
C3_DIR = "research/revamp/c3"
MAIN_CONSTANTS = "analysis/revamp/main/constants.py"

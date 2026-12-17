"""Layout resolution shared by the AM-11 tests; works unchanged in the staged layout (research/revamp/design/am11_staging/tests) and after the patch is applied
(analysis/revamp/main/tests).
STAGE: the folder above tests/ (holds the PATCHED engine, models, executors, roster, analyze_main and the new am11_* modules in both layouts).
MAIN : the folder holding the unchanged project modules (constants, endpoints, data_loader, main_config.json ...): analysis/revamp/main when staged, STAGE once applied.
ROOT : the project root (first parent holding tools/freeze_c02.py).
REF  : tests/fixtures/pre_am11, the five PRE-AM11 source files saved by make_frozen_reference.py before the patch; every 'frozen against patched' comparison
       loads the frozen side from here, never from analysis/revamp/main (which holds the patched files after application)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = next(p for p in STAGE.parents if (p / "tools" / "freeze_c02.py").is_file())
MAIN = STAGE if (STAGE / "data_loader.py").is_file() else ROOT / "analysis" / "revamp" / "main"
REF = HERE / "fixtures" / "pre_am11"

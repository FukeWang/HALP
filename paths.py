"""Central path configuration.

Every script resolves the data, run and result directories through this module,
so nothing depends on the absolute paths of the original author's machine.

Layout is detected automatically, supporting both:

    <root>/code/*.py + <root>/data/scd_ml_data/     (packaged layout)
    <root>/*.py       + <root>/data/scd_ml_data/     (repository layout)

Environment variables override the defaults:

    HALP_DATA_DIR      data directory
    HALP_RUNS_DIR      training output directory
    HALP_RESULTS_DIR   aggregated results directory
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# If this file sits in a "code" subdirectory, the package root is one level up.
# Otherwise the scripts live at the repository root.
PKG_ROOT = _HERE.parent if _HERE.name == "code" else _HERE

DATA_DIR = Path(os.environ.get("HALP_DATA_DIR", PKG_ROOT / "data" / "scd_ml_data"))
RUNS_DIR = Path(os.environ.get("HALP_RUNS_DIR", PKG_ROOT / "runs"))
RESULTS_DIR = Path(os.environ.get("HALP_RESULTS_DIR", PKG_ROOT / "results"))

for _d in (RUNS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

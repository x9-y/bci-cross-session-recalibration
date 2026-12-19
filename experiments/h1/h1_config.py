"""Paths for the FALCON H1 analysis scripts.

By default data are expected under <repo>/external/falcon_h1. Override with:
  FALCON_H1_ROOT, FALCON_H1_FEATURE_CACHE, FALCON_H1_OUTPUT_ROOT.
"""

from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

DATA_ROOT = Path(os.environ.get("FALCON_H1_ROOT", REPO_ROOT / "external" / "falcon_h1"))
FEATURE_CACHE = Path(
    os.environ.get("FALCON_H1_FEATURE_CACHE", DATA_ROOT / "features")
)
OUTPUT_ROOT = Path(
    os.environ.get("FALCON_H1_OUTPUT_ROOT", HERE / "results")
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

"""Where data and caches live. Everything under data/ is rebuilt by scripts, never committed."""

from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    env = os.environ.get("DOCUMENT_VARIANT_DISCOVERY_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


ROOT = _find_root()
DATA = ROOT / "data"
RAW = DATA / "raw"            # the dataset's parquet files, as downloaded
THUMBS = DATA / "thumbs"      # one JPEG per card, long side 1024 px
CARDS = DATA / "cards.parquet"  # one row per card: ids, metadata, OCR text, image size
FEATURES = DATA / "features"  # embeddings and other per-card features
SHEETS = DATA / "sheets"      # contact sheets (PNG)
OUTPUTS = ROOT / "outputs"    # deliverable files: taxonomy, assignments (committed)

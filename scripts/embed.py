"""Embed every card and cache the result in data/features/.

Run from the repo root:  uv run python -I scripts/embed.py [model_name] [--flatten]
--flatten divides out the paper background (kept only for the comparison in the notebook).
"""

import sys

from document_variant_discovery.data import load_cards
from document_variant_discovery.features import ensure_embeddings

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["facebook/dinov2-small"]
    for name in names:
        print(ensure_embeddings(load_cards().index.tolist(), name, flatten="--flatten" in sys.argv))

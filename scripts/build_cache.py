"""Build data/thumbs/*.jpg and data/cards.parquet (downloads the raw parquet files if missing).

Run from the repo root:  uv run python -I scripts/build_cache.py
"""

from document_variant_discovery.data import build_cache, download_raw
from document_variant_discovery.profiles import SOUTHBOROUGH

if __name__ == "__main__":
    download_raw(SOUTHBOROUGH)
    build_cache(SOUTHBOROUGH)

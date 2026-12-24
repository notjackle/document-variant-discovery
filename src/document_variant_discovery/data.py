"""Generic data access: the card table, thumbnails and full-resolution images.

`ensure_cards(profile)` does everything from scratch when the cache is missing (as on Colab):
download the parquet files, write thumbnails, write the card table.

A card is identified by `card_id` = "<source code>-<page, 5 digits>", e.g. "death-00012".
The card table (data/cards.parquet) keeps, for each card, which parquet file and row its
full-resolution image lives in, so any card can be re-read at full size on demand.
"""

from __future__ import annotations

import io
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from document_variant_discovery import paths
from document_variant_discovery.profile import CollectionProfile

THUMB_LONG_SIDE = 1024


def make_card_id(source_code: str, page: int) -> str:
    return f"{source_code}-{int(page):05d}"


def thumb_path(card_id: str) -> Path:
    return paths.THUMBS / f"{card_id}.jpg"


def load_cards() -> pd.DataFrame:
    """The card table, indexed by card_id."""
    return pd.read_parquet(paths.CARDS).set_index("card_id")


def load_thumb(card_id: str) -> Image.Image:
    return Image.open(thumb_path(card_id)).convert("RGB")


def load_full_image(cards: pd.DataFrame, card_id: str) -> Image.Image:
    """Full-resolution scan, read back from the raw parquet file."""
    row = cards.loc[card_id]
    pf = pq.ParquetFile(paths.RAW / row["raw_file"])
    table = pf.read_row_group(int(row["raw_row_group"]), columns=["image"])
    blob = table.column("image")[int(row["raw_row_in_group"])].as_py()["bytes"]
    return Image.open(io.BytesIO(blob)).convert("RGB")


def decode_thumbnail(blob: bytes, long_side: int = THUMB_LONG_SIDE) -> tuple[Image.Image, tuple[int, int]]:
    """Decode a JPEG at reduced scale (fast), then resize so the long side is `long_side`.
    Returns the thumbnail and the original (width, height)."""
    im = Image.open(io.BytesIO(blob))
    original_size = im.size
    im.draft("RGB", (long_side, long_side))  # JPEG decoder skips detail we would throw away
    im = im.convert("RGB")
    scale = long_side / max(im.size)
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
    return im, original_size


def build_row_group(profile: CollectionProfile, raw_file: str, row_group: int) -> list[dict]:
    """Write thumbnails for one parquet row group and return its card-table rows."""
    pf = pq.ParquetFile(paths.RAW / raw_file)
    table = pf.read_row_group(row_group, columns=["image", "ocr_text", "page", profile.source_column])
    rows = []
    for i, rec in enumerate(table.to_pylist()):
        source_id = rec[profile.source_column]
        card_id = make_card_id(profile.code(source_id), rec["page"])
        blob = rec["image"]["bytes"]
        out = thumb_path(card_id)
        if out.exists():
            with Image.open(out) as t:
                thumb_size = t.size
            with Image.open(io.BytesIO(blob)) as o:
                original_size = o.size
        else:
            thumb, original_size = decode_thumbnail(blob)
            thumb.save(out, "JPEG", quality=88)
            thumb_size = thumb.size
        ocr = rec["ocr_text"] or ""
        rows.append(
            {
                "card_id": card_id,
                "source_id": source_id,
                "source": profile.code(source_id),
                "page": int(rec["page"]),
                "ocr_text": ocr,
                "ocr_chars": len(ocr),
                "ocr_words": len(ocr.split()),
                "width": original_size[0],
                "height": original_size[1],
                "thumb_width": thumb_size[0],
                "thumb_height": thumb_size[1],
                "jpeg_bytes": len(blob),
                "raw_file": raw_file,
                "raw_row_group": row_group,
                "raw_row_in_group": i,
            }
        )
    return rows


def download_raw(profile: CollectionProfile) -> None:
    """Fetch the collection's parquet files from the Hugging Face Hub into data/raw/ (about 3.9 GB here)."""
    from huggingface_hub import hf_hub_download, list_repo_files

    paths.RAW.mkdir(parents=True, exist_ok=True)
    for name in list_repo_files(profile.hf_dataset, repo_type="dataset"):
        target = paths.RAW / Path(name).name
        if name.endswith(".parquet") and not target.exists():
            got = hf_hub_download(profile.hf_dataset, name, repo_type="dataset", local_dir=paths.DATA / "_hf")
            os.replace(got, target)


def build_cache(profile: CollectionProfile, workers: int | None = None) -> pd.DataFrame:
    """Write data/thumbs/*.jpg and data/cards.parquet. Safe to re-run: existing thumbnails are kept."""
    paths.THUMBS.mkdir(parents=True, exist_ok=True)
    jobs = [
        (f.name, g)
        for f in sorted(paths.RAW.glob("*.parquet"))
        for g in range(pq.ParquetFile(f).metadata.num_row_groups)
    ]
    t0, rows = time.time(), []
    # "spawn" starts clean workers. Linux would copy this process instead, which can hang once the notebook runs threads
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers or min(6, os.cpu_count() or 2), mp_context=spawn) as pool:
        futures = [pool.submit(build_row_group, profile, f, g) for f, g in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            rows.extend(fut.result())
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} row groups, {len(rows)} cards, {time.time() - t0:.0f}s", flush=True)
    cards = pd.DataFrame(rows).sort_values(["source", "page"]).reset_index(drop=True)
    assert cards["card_id"].is_unique, "card ids must be unique"
    cards.to_parquet(paths.CARDS, index=False)
    return cards


def ensure_cards(profile: CollectionProfile) -> pd.DataFrame:
    """The card table, built from scratch if it is not cached yet."""
    if not paths.CARDS.exists():
        download_raw(profile)
        build_cache(profile)
    return load_cards()

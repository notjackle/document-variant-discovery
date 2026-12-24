"""Per-card features. Generic: nothing here knows about a particular collection.

Image embedding: DINOv2 (see the notebook section "Why DINOv2 and UMAP").
  - Input is greyscale, copied to 3 channels. Ink and card-stock colour must not split a variant
    (granularity rule), so the model never sees colour.
  - flatten=True also divides out the paper background. It was tested and NOT adopted (default off):
    it changed neither the neighbours nor the clusters for the better (notebook section 5).
  - Input size 448 x 294 px (32 x 21 patches of 14 px) keeps the cards' ~3:2 shape.
  - We keep three views of the output:
      cls   the model's global summary token
      mean  the average of all patch tokens
      grid  patch tokens averaged over a coarse 3 x 4 grid, which keeps *where* things are on the card
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image

from document_variant_discovery import paths
from document_variant_discovery.data import thumb_path

DINO_INPUT_W, DINO_INPUT_H = 448, 294
GRID_ROWS, GRID_COLS = 3, 4
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def flatten_background(grey: np.ndarray, window: int = 25, max_gain: float = 4.0) -> np.ndarray:
    """Divide out the paper: 1.0 = bare paper, lower = ink. `grey` is a float array in 0..1.

    The paper brightness at each point is the local maximum (ink is darker than paper), smoothed.
    Ink contrast is then stretched, by at most `max_gain`, so noise on an empty card stays faint."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    paper = gaussian_filter(maximum_filter(grey, size=window), sigma=window / 3)
    ink = np.clip(1.0 - grey / np.maximum(paper, 1e-3), 0, 1)
    gain = min(max_gain, 0.6 / max(float(np.percentile(ink, 99)), 1e-3))
    return 1.0 - np.clip(ink * max(gain, 1.0), 0, 1)


def preprocess(img: Image.Image, flatten: bool = False) -> np.ndarray:
    grey = img.convert("L").resize((DINO_INPUT_W, DINO_INPUT_H), Image.Resampling.BILINEAR)
    arr = np.asarray(grey, dtype=np.float32) / 255.0
    if flatten:
        arr = flatten_background(arr).astype(np.float32)
    arr = np.repeat(arr[..., None], 3, axis=2)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)  # C, H, W


def load_dino(model_name: str = "facebook/dinov2-small", device: str | None = None):
    from transformers import AutoModel

    device = device or pick_device()
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    return model, device


@torch.no_grad()
def embed_arrays(
    arrays: Iterable[np.ndarray], model, device: str, batch_size: int = 32
) -> dict[str, np.ndarray]:
    """Embed preprocessed images (see `preprocess`). Returns {"cls": (n, d), "mean": (n, d), "grid": (n, rows*cols*d)}."""
    out = {"cls": [], "mean": [], "grid": []}
    batch: list[np.ndarray] = []

    def flush() -> None:
        x = torch.from_numpy(np.stack(batch)).to(device)
        h = model(pixel_values=x).last_hidden_state  # (b, 1 + n_patches, d)
        cls, patches = h[:, 0], h[:, 1:]
        ph, pw = DINO_INPUT_H // 14, DINO_INPUT_W // 14
        grid = patches.reshape(len(batch), ph, pw, -1).permute(0, 3, 1, 2)  # b, d, ph, pw
        grid = torch.nn.functional.adaptive_avg_pool2d(grid, (GRID_ROWS, GRID_COLS))
        out["cls"].append(cls.float().cpu().numpy())
        out["mean"].append(patches.mean(1).float().cpu().numpy())
        out["grid"].append(grid.flatten(1).float().cpu().numpy())
        batch.clear()

    for arr in arrays:
        batch.append(arr)
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    return {k: np.concatenate(v).astype(np.float16) for k, v in out.items()}


def _load_and_preprocess(card_id: str, flatten: bool) -> np.ndarray:
    im = Image.open(thumb_path(card_id))
    im.draft("L", (DINO_INPUT_W, DINO_INPUT_H))  # decode at reduced scale: much faster, same result size
    return preprocess(im, flatten)


def embed_cards(
    card_ids: Sequence[str], model_name: str = "facebook/dinov2-small", flatten: bool = False, batch_size: int = 32
) -> dict[str, np.ndarray]:
    model, device = load_dino(model_name)
    with ThreadPoolExecutor(max_workers=6) as pool:
        # small chunks keep memory flat: at most `chunk` preprocessed cards wait for the model
        chunk = batch_size * 8
        arrays = (
            a for i in range(0, len(card_ids), chunk)
            for a in pool.map(lambda c: _load_and_preprocess(c, flatten), card_ids[i : i + chunk])
        )
        return embed_arrays(arrays, model, device, batch_size)


def ensure_embeddings(
    card_ids: Sequence[str], model_name: str = "facebook/dinov2-small", flatten: bool = False
) -> str:
    """Compute the embeddings unless cached in data/features/. Returns the cache name for load_features()."""
    name = model_name.split("/")[-1] + ("-flat" if flatten else "")
    out = paths.FEATURES / f"{name}.npz"
    if not out.exists():
        paths.FEATURES.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        feats = embed_cards(list(card_ids), model_name, flatten)
        np.savez(out, card_id=np.array(list(card_ids)), **feats)
        print(f"{name}: embedded {len(card_ids)} cards in {time.time() - t0:.0f}s")
    return name


def _scan_stats_one(card_id: str) -> tuple:
    im = Image.open(thumb_path(card_id))
    im.draft("RGB", (256, 170))
    hsv = np.asarray(im.convert("RGB").resize((192, 128)).convert("HSV"), dtype=np.float32)
    hue, sat, val = hsv[..., 0] / 255 * 360, hsv[..., 1] / 255, hsv[..., 2] / 255
    vivid = sat > 0.25
    ink = 1.0 - flatten_background(val, window=15, max_gain=1.0)
    return float(np.median(sat)), float(vivid.mean()), float(np.median(hue[vivid])) if vivid.any() else np.nan, float((ink > 0.15).mean())


def scan_stats(card_ids: Sequence[str]) -> pd.DataFrame:
    """Cheap facts about each scan: paper colour and how much of the card is inked."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(_scan_stats_one, card_ids))
    return pd.DataFrame(rows, columns=["saturation", "vivid_share", "vivid_hue", "ink_share"], index=pd.Index(card_ids, name="card_id"))

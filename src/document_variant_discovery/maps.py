"""2-D maps of the collection, for looking (not for clustering decisions).

UMAP to 2-D is used only to *see* the structure. Clustering runs on the embeddings (document_variant_discovery/cluster.py).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from PIL import Image

from document_variant_discovery import paths
from document_variant_discovery.data import load_thumb


def load_features(model: str = "dinov2-small", view: str = "grid") -> pd.DataFrame:
    """Embeddings as a DataFrame indexed by card_id (float32, L2-normalised rows)."""
    z = np.load(paths.FEATURES / f"{model}.npz")
    x = z[view].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return pd.DataFrame(x, index=pd.Index(z["card_id"], name="card_id"))


def reduce(x: np.ndarray, n_components: int = 2, pca_dims: int = 50, seed: int = 0, n_neighbors: int = 30) -> np.ndarray:
    """PCA (denoise, speed) then UMAP."""
    import umap
    from sklearn.decomposition import PCA

    xp = PCA(n_components=min(pca_dims, x.shape[1]), random_state=seed).fit_transform(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # a fixed seed makes UMAP run on one core, and it warns about that
        return umap.UMAP(
            n_components=n_components, n_neighbors=n_neighbors, min_dist=0.05 if n_components == 2 else 0.0,
            metric="euclidean", random_state=seed,
        ).fit_transform(xp)


def thumbnail_scatter(
    card_ids: list[str], xy: np.ndarray, size: int = 2400, thumb: int = 70, n: int = 500, seed: int = 0
) -> Image.Image:
    """Place small thumbnails at their 2-D map positions (a random subset of n cards)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(card_ids), size=min(n, len(card_ids)), replace=False)
    lo, hi = xy.min(0), xy.max(0)
    canvas = Image.new("RGB", (size, size), "white")
    for i in pick:
        u, v = (xy[i] - lo) / (hi - lo + 1e-9)
        im = load_thumb(card_ids[i])
        im.thumbnail((thumb, thumb))
        canvas.paste(im, (int(u * (size - thumb)), int((1 - v) * (size - thumb))))
    return canvas

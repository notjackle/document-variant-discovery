"""Inference: put new pages into the variants that discovery found, without building the tree again.

  describe   turn page images into the numbers discovery used (DINOv2, 3 x 4 grid)
  fit        turn a finished discovery into a small model: the 50 components, and the centre and reach of every leaf
  assign     the model's answer for each page: variant, layout, margin, and a reason if a person should look at it

A page goes to the leaf with the nearest centre. A person should look at it if that leaf is Other, if another variant
is almost as close (a low margin), or if the page lies further out than 99% of the leaf's own cards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

from document_variant_discovery.data import THUMB_LONG_SIDE
from document_variant_discovery.features import embed_arrays, load_dino, preprocess
from document_variant_discovery.review import LOW_MARGIN

REACH = 0.99


def describe(images: Iterable[Image.Image]) -> np.ndarray:
    """One row of 4,608 numbers per image, scaled to length 1 as in `load_features`. Any size and colour mode."""
    def shrink(im: Image.Image) -> Image.Image:
        im = im.convert("RGB")
        im.thumbnail((THUMB_LONG_SIDE, THUMB_LONG_SIDE), Image.Resampling.LANCZOS)
        return im

    model, device = load_dino()
    x = embed_arrays((preprocess(shrink(im)) for im in images), model, device)["grid"].astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


@dataclass
class VariantModel:
    mean: np.ndarray         # of the 4,608 numbers
    components: np.ndarray   # 50 x 4,608
    centre: np.ndarray       # leaves x 50
    reach: np.ndarray        # per leaf: the distance to its centre that holds 99% of its own cards
    variant: np.ndarray      # per leaf
    layout: np.ndarray       # per leaf

    def assign(self, features: np.ndarray, index=None, other: str = "O") -> pd.DataFrame:
        x = (np.asarray(features, dtype=np.float32) - self.mean) @ self.components.T
        d = np.linalg.norm(x[:, None] - self.centre[None], axis=2)
        leaf, rows = d.argmin(1), np.arange(len(d))
        rival = np.where(self.variant[None] != self.variant[leaf][:, None], d, np.inf).min(1)
        out = pd.DataFrame({"variant": self.variant[leaf], "layout": self.layout[leaf], "margin": 1 - d[rows, leaf] / rival}, index=index)
        checks = {"in Other": out["variant"] == other, "unclear variant": out["margin"] < LOW_MARGIN, "unlike the known cards": d[rows, leaf] > self.reach[leaf]}
        out["review"] = ["; ".join(name for name, c in zip(checks, row) if c) for row in zip(*checks.values())]
        return out

    def save(self, path: Path) -> None:
        np.savez(path, **{k: v.astype(str) if v.dtype == object else v for k, v in vars(self).items()})

    @classmethod
    def load(cls, path: Path) -> VariantModel:
        with np.load(path) as d:
            return cls(**{k: d[k].astype(object) if d[k].dtype.kind == "U" else d[k] for k in d.files})


def fit(features: np.ndarray, leaf: np.ndarray, layout_of: dict[int, object], dims: int = 50) -> VariantModel:
    """features: the rows discovery ran on. leaf: the leaf of each row. layout_of: {leaf: Layout}, from name_leaves."""
    from sklearn.decomposition import PCA

    features = np.asarray(features, dtype=np.float32)
    pca = PCA(n_components=dims, random_state=0).fit(features)
    x = (features - pca.mean_) @ pca.components_.T
    ids = np.unique(leaf)
    centre = np.stack([x[leaf == k].mean(0) for k in ids])
    reach = np.array([np.quantile(np.linalg.norm(x[leaf == k] - c, axis=1), REACH) for k, c in zip(ids, centre)])
    names = [layout_of[int(k)] for k in ids]
    return VariantModel(pca.mean_.astype(np.float32), pca.components_.astype(np.float32), centre.astype(np.float32), reach.astype(np.float32),
                        np.array([n.variant for n in names], dtype=object), np.array([n.name for n in names], dtype=object))

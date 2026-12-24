"""The hand-labelled reference set: which cards to label, and reading the labels back.

The sample is drawn once, before any label exists, and committed with its weights.
  - Strata: every variant, split into typical and borderline cards. Small variants and borderline cards are
    over-sampled, because that is where errors are expected. `weight` says how many cards each one stands for.
  - Anchor cards are left out: they named the leaves, and the labelling page shows them as examples.
  - Some cards come back later in the queue, to measure how consistent the labeller is.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def margin(x: np.ndarray, leaf: np.ndarray, variant: np.ndarray) -> np.ndarray:
    """How clearly each card belongs to its variant: 1 - (distance to the nearest leaf centre of its own variant)
    / (distance to the nearest leaf centre of any other variant). At or below 0, another variant is as close."""
    ids = np.unique(leaf)
    centre = np.stack([x[leaf == k].mean(0) for k in ids])
    owner = np.array([variant[leaf == k][0] for k in ids], dtype=object)
    d = np.sqrt(np.maximum((x**2).sum(1)[:, None] - 2 * x @ centre.T + (centre**2).sum(1), 0))
    own = np.where(owner[None, :] == variant[:, None], d, np.inf).min(1)
    other = np.where(owner[None, :] != variant[:, None], d, np.inf).min(1)
    return 1 - own / other


def draw_sample(cards: pd.DataFrame, sizes: dict[str, int], exclude: set[str], repeats: int = 20,
                borderline: float = 0.10, borderline_share: float = 1 / 3, seed: int = 2026) -> pd.DataFrame:
    """cards needs the columns variant and margin. The `borderline` share of each variant with the lowest margin is
    its own stratum and gets `borderline_share` of the variant's sample. Returns one row per item, in labelling order."""
    rng = np.random.default_rng(seed)
    pool = cards[~cards.index.isin(exclude)]
    picks = []
    for v, n in sizes.items():
        c = pool[pool["variant"] == v].sort_values("margin")
        cut = max(round(len(c) * borderline), round(n * borderline_share))
        for band, part, m in (("borderline", c.iloc[:cut], round(n * borderline_share)), ("typical", c.iloc[cut:], n - round(n * borderline_share))):
            ids = rng.choice(part.index, m, replace=False)
            picks.append(pd.DataFrame({"card_id": ids, "predicted": v, "band": band, "margin": part.loc[ids, "margin"].round(4).to_numpy(), "weight": round(len(part) / m, 3)}))
    first = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    # repeats: shown first in the opening half, and again among the last items
    again = first.iloc[np.sort(rng.choice(len(first) // 2, repeats, replace=False))].copy()
    again["repeat_of"] = again.index + 1
    tail = len(first) - 2 * repeats
    order = pd.concat([first.iloc[tail:], again]).sample(frac=1, random_state=seed + 1)
    items = pd.concat([first.iloc[:tail], order]).reset_index(drop=True)
    items.insert(0, "item", items.index + 1)
    items["repeat_of"] = items["repeat_of"].astype("Int64")
    return items[["item", "card_id", "repeat_of", "predicted", "band", "margin", "weight"]]


def load_labels(gold_dir: Path) -> pd.DataFrame:
    """The sample with its labels. The log keeps every answer; the last one for an item counts."""
    sample = pd.read_csv(gold_dir / "sample.csv", dtype={"repeat_of": "Int64"}).set_index("item")
    log = gold_dir / "labels.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    if not rows:
        return sample.iloc[:0]
    labels = pd.DataFrame(rows).groupby("item").tail(1).set_index("item")
    if not (labels["card_id"] == sample["card_id"].reindex(labels.index)).all():
        raise ValueError("labels.jsonl does not belong to this sample.csv")
    return sample.join(labels.drop(columns="card_id"), how="inner")


def load_table(profile_name: str) -> pd.DataFrame:
    """The finished labels, one row per labelled item, shipped with the profile (written by scripts/export_gold.py)."""
    path = Path(__file__).with_name("profiles") / f"{profile_name}_gold.csv"
    return pd.read_csv(path, dtype={"repeat_of": "Int64"}).set_index("item")


def at_least(right: int, n: int, confidence: float = 0.95) -> float:
    """Exact lower bound on a proportion: the lowest true value that still gives `right` of `n` with probability 5%."""
    from scipy.stats import beta

    return float(beta.ppf(1 - confidence, right, n - right + 1)) if right else 0.0


def worst_error_if_none_found(n: np.ndarray, size: np.ndarray, confidence: float = 0.95) -> float:
    """The highest error rate over the whole collection that could still produce no error in a stratified sample.
    n: cards labelled per stratum. size: cards each stratum stands for. Assumes the worst split of errors over strata."""
    from scipy.optimize import minimize

    n, share = np.asarray(n, dtype=float), np.asarray(size, dtype=float) / np.sum(size)
    room = {"type": "ineq", "fun": lambda p: (n * np.log1p(-p)).sum() - np.log(1 - confidence)}
    best = minimize(lambda p: -(share @ p), np.full(len(n), 0.01), bounds=[(0, 0.9)] * len(n), constraints=room, method="SLSQP")
    if not best.success:
        raise RuntimeError(best.message)
    return float(-best.fun)

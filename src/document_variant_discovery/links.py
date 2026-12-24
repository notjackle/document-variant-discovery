"""Links between cards: the parts of one record, and two copies of the same card.

  fronts          a continuation card or form back -> the front it belongs to, from page order
  ink_similarity  how alike two filled-in forms are, from where the added ink sits (no reading needed)
  match_copies    each card of an old copy -> its twin in the new copy, from the ink and the filing order
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OFF_PLACE = 0.1                  # price, in standard deviations, of each card a pair is away from its expected place


def fronts(cards: pd.DataFrame, front_of: dict[str, str]) -> pd.Series:
    """front_of: variant of a second part -> variant of its front. A second part directly follows its front;
    if the card before it is anything else, it gets no link."""
    order = cards.sort_values(["source", "page"])
    before = order.index.to_series().groupby(order["source"]).shift(1)
    fits = order["variant"].map(front_of).eq(order["variant"].groupby(order["source"]).shift(1)) & before.notna()
    return before.where(fits, None).reindex(cards.index).rename("front")


def ink_similarity(a: np.ndarray, b: np.ndarray, reach: int = 2) -> np.ndarray:
    """Correlation of every ink map in a with every one in b, at the best shift of up to `reach` cells.
    What most cards share (the same fields filled in) is taken out first, so only the differences count."""
    z = np.sqrt(np.concatenate([a, b]).astype(np.float32))
    z -= z.mean(0)
    z /= np.sqrt((z**2).sum((1, 2), keepdims=True)) + 1e-6
    h, w = z.shape[1:]
    f = np.fft.rfft2(z, s=(h + reach, w + reach)).astype(np.complex64)
    shifts = np.r_[0 : reach + 1, -reach:0]
    fb = f[len(a) :]
    return np.stack([np.fft.irfft2(fb * np.conj(fa), s=(h + reach, w + reach))[:, shifts][:, :, shifts].max((1, 2)) for fa in f[: len(a)]])


def _in_step(s: np.ndarray, price: float) -> tuple[np.ndarray, np.ndarray]:
    """The best chain of pairs that runs through both copies in the same order (each pair must be worth its price)."""
    n, m = s.shape
    best = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        best[i, 1:] = np.maximum.accumulate(np.maximum(best[i - 1, 1:], best[i - 1, :-1] + s[i - 1] - price))
    i, j, pairs = n, m, []
    while i and j:
        if best[i, j] == best[i - 1, j]:
            i -= 1
        elif best[i, j] == best[i, j - 1]:
            j -= 1
        else:
            i, j = i - 1, j - 1
            pairs.append((i, j))
    return tuple(np.array(pairs[::-1]).T)


def match_copies(sims: list[np.ndarray], use_order: bool = True) -> np.ndarray:
    """sims: one similarity table per side of the card (old copy x new copy), both in filing order.
    Returns, for every old card, the row of its twin. Each new card is used at most once."""
    from scipy.optimize import linear_sum_assignment

    s = sum((x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True) for x in sims)
    if use_order:       # both copies are filed by name, so a twin should sit near its place in the chain
        old, new = _in_step(s, price=2.0 * len(sims))
        place = np.interp(np.arange(s.shape[0]), old, new)
        s = s - OFF_PLACE * np.abs(np.arange(s.shape[1])[None] - place[:, None])
    return linear_sum_assignment(-s)[1]

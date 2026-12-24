"""Discovery: one hierarchical tree over all cards, cut into small groups ("leaves") that a person names.

  tree_space       PCA to 50 dimensions of the DINOv2 grid embedding (removes noise)
  ward_tree        Ward linkage over every card. Deterministic: no random seed, no sampling
  leaves           cut the tree into k groups, numbered top to bottom as drawn
  name_leaves      name each leaf by a vote of the profile's hand-checked anchor cards
  plot_dendrogram  the tree, with a typical card and the number of cards at every leaf
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from document_variant_discovery.data import load_thumb

SOURCE_COLORS = ["#4C72B0", "#55A868", "#DD8452", "#8172B3"]


def tree_space(x: np.ndarray, dims: int = 50) -> np.ndarray:
    from sklearn.decomposition import PCA

    return PCA(n_components=dims, random_state=0).fit_transform(x)


def ward_tree(x: np.ndarray) -> np.ndarray:
    from scipy.cluster.hierarchy import linkage

    return linkage(x, "ward")


def leaves(z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut the tree into k groups. Returns (leaf number 0..k-1 of every card, linkage matrix over the
    k leaves whose last column counts cards). Leaf 0 is drawn at the top."""
    n = len(z) + 1
    parent = np.arange(2 * n - 1)
    for i, (a, b, _, _) in enumerate(z[: n - k]):
        parent[int(a)] = parent[int(b)] = n + i
    for i in range(2 * n - 2, -1, -1):       # parents have higher numbers, so one pass resolves roots
        parent[i] = parent[parent[i]]
    node = parent[:n]                        # the tree node each card ends up in
    ids = {v: i for i, v in enumerate(np.unique(node))}
    top = []
    for i, (a, b, h, cnt) in enumerate(z[n - k :]):
        top.append([ids[int(a)], ids[int(b)], h, cnt])
        ids[n + (n - k) + i] = k + i
    top = np.array(top, dtype=float)
    drawn, stack = [], [2 * k - 2]            # walk the tree from the root to get the drawing order
    while stack:
        v = stack.pop()
        if v < k:
            drawn.append(v)
        else:
            stack += [int(top[v - k, 1]), int(top[v - k, 0])]
    rename = {old: new for new, old in enumerate(drawn)}
    top[:, :2] = [[rename.get(int(a), a), rename.get(int(b), b)] for a, b in top[:, :2]]
    first = {v: i for i, v in enumerate(np.unique(node))}
    return np.array([rename[first[v]] for v in node]), top


def typical_cards(x: np.ndarray, leaf: np.ndarray, n: int = 1) -> dict[int, np.ndarray]:
    """Row positions of the n cards closest to each leaf's centre."""
    out = {}
    for k in np.unique(leaf):
        idx = np.flatnonzero(leaf == k)
        out[int(k)] = idx[np.argsort(((x[idx] - x[idx].mean(0)) ** 2).sum(1))[:n]]
    return out


def name_leaves(leaf: pd.Series, x: np.ndarray, layouts) -> tuple[dict[int, object], list[str]]:
    """Name each leaf by a vote of the profile's anchor cards. Returns ({leaf: Layout}, notes for a person to read).

    A leaf without anchors takes the layout whose anchors are closest to its centre. Two leaves may share a layout
    name. A leaf that holds anchors of different *variants* is reported, because then the cut is too coarse."""
    row = {c: i for i, c in enumerate(leaf.index)}
    k = leaf.to_numpy()
    anchors = [(lay, [row[a] for a in lay.anchors if a in row]) for lay in layouts]
    anchors = [(lay, rows) for lay, rows in anchors if rows]
    centre = np.stack([x[rows].mean(0) for _, rows in anchors])
    names, notes = {}, []
    for v in np.unique(k):
        votes = np.array([(k[rows] == v).sum() for _, rows in anchors])
        if votes.any():
            names[int(v)] = anchors[int(votes.argmax())][0]
            inside = {lay.variant for (lay, _), n in zip(anchors, votes) if n}
            if len(inside) > 1:
                notes.append(f"L{v + 1} holds anchors of {sorted(inside)}: cut the tree finer or look at it")
        else:
            nearest = ((centre - x[k == v].mean(0)) ** 2).sum(1).argmin()
            names[int(v)] = anchors[int(nearest)][0]
            notes.append(f"L{v + 1} holds no anchor: named after the nearest layout ({names[int(v)].variant}, {names[int(v)].name})")
    return names, notes


def plot_dendrogram(top, leaf, x, cards: pd.DataFrame, names: dict[int, str], colors: dict[int, str] | None = None):
    """Horizontal dendrogram. At each leaf: a typical card, the leaf's name, and its card count split by source.
    Blue numbers count the cards below each merge."""
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    k = len(top) + 1
    colors = colors or {}
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(18, 0.66 * k + 1), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.95}, sharey=True)
    pos = {i: float(k - 1 - i) for i in range(k)}
    height = {i: 0.0 for i in range(k)}
    for i, (a, b, h, cnt) in enumerate(top):
        a, b, h = int(a), int(b), float(np.sqrt(h))     # square root, so that the small merges stay readable
        ax.plot([height[a], h, h, height[b]], [pos[a], pos[a], pos[b], pos[b]], color="#555555", lw=1.3)
        pos[k + i], height[k + i] = (pos[a] + pos[b]) / 2, h
        ax.annotate(f"{int(cnt):,}", (h, pos[k + i]), xytext=(-4, 1), textcoords="offset points", fontsize=8.5, ha="right", va="bottom", color="#1f4e9c")
    ticks = [0, 2, 5, 10, 20, 30]
    ax.set_xticks(np.sqrt(ticks), ticks)
    ax.set_xlim(np.sqrt(top[:, 2].max()) * 1.1, 0)
    ax.set_xlabel("Ward distance at which groups merge (square-root scale); blue = cards below the merge")
    typical = typical_cards(x, leaf)
    sources = list(pd.unique(cards["source"]))
    biggest = np.bincount(leaf).max()
    for i in range(k):
        im = load_thumb(cards.index[typical[i][0]])
        im = im.resize((168, 112))
        ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(im), zoom=0.36), (0, pos[i]), xybox=(38, 0), boxcoords="offset points", pad=0.05, bboxprops={"lw": 0.4}, annotation_clip=False))
        ax.annotate(f"L{i + 1}  {names.get(i, '')}", (0, pos[i]), xytext=(76, 0), textcoords="offset points", va="center", fontsize=10, color=colors.get(i, "black"), annotation_clip=False)
        left = 0
        for s, col in zip(sources, SOURCE_COLORS):
            m = int(((leaf == i) & (cards["source"].values == s)).sum())
            axb.barh(pos[i], m, left=left, height=0.62, color=col, label=s if i == 0 else None)
            left += m
        axb.text(left + biggest * 0.01, pos[i], f"{left:,}  ({left / len(leaf):.1%})", va="center", fontsize=9.5)
    axb.set_xlim(0, biggest * 1.25)
    axb.set_xlabel("cards")
    axb.legend(loc="lower right", frameon=False, title="source")
    for a in (ax, axb):
        a.tick_params(left=False, labelleft=False)
        for side in ("left", "top", "right"):
            a.spines[side].set_visible(False)
    ax.set_ylim(-0.7, k - 0.3)
    return fig


def agreement(groups: np.ndarray, labels: pd.Series) -> float:
    """Share of labelled cards whose label is the most common one in their group (cards without a label are ignored)."""
    has = labels.notna().to_numpy()
    lab = labels[has].astype(str).to_numpy()
    return float(pd.Series(lab).groupby(groups[has]).agg(lambda v: v.value_counts().iloc[0]).sum() / has.sum())

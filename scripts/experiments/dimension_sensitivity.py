"""Do the results depend on the number of dimensions? (notebook section 6.1)

  tree  Ward tree at 20, 50 (adopted), 100 and 200 principal components
  umap  UMAP to 5, 10 (planned) and 20 dimensions -> HDBSCAN -> average-linkage tree over the clusters

Agreement: share of OCR-readable cards whose OCR layout is the most common one in their group.
Stability: adjusted Rand index. For the tree, the full tree against ten 80% subsamples (the same ten as section 6.2).
           For umap, the mean over all pairs of four random seeds. The two are not directly comparable.
Same variant: share of cards that keep the variant they have now (tree at 50 components, 24 leaves, named by anchors).

Run:  uv run python -I scripts/experiments/dimension_sensitivity.py [output.csv]    (about 80 seconds)
"""

import itertools
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
KS, SEEDS, SUBSAMPLES = [12, 16, 24], 4, 10
TREE_DIMS, ADOPTED, UMAP_DIMS = [20, 50, 100, 200], 50, [5, 10, 20]


def load():
    from document_variant_discovery.data import load_cards
    from document_variant_discovery.maps import load_features
    from document_variant_discovery.profiles.southborough import ocr_layouts

    cards = load_cards()
    return cards, load_features("dinov2-small", "grid").loc[cards.index].values, ocr_layouts(cards)


def tree_run(dims: int) -> dict:
    from sklearn.metrics import adjusted_rand_score as ari

    from document_variant_discovery.cluster import agreement, leaves, name_leaves, tree_space, ward_tree
    from document_variant_discovery.profiles import SOUTHBOROUGH

    cards, f, ocr = load()
    x = tree_space(f, dims)
    z, rng = ward_tree(x), np.random.default_rng(0)
    subs = [np.sort(rng.choice(len(x), int(0.8 * len(x)), replace=False)) for _ in range(SUBSAMPLES)]
    trees = [ward_tree(x[i]) for i in subs]
    out = {"kept": float(x.var(0).sum() / f.var(0).sum())}
    for k in KS:
        g = leaves(z, k)[0]
        s = [ari(g[i], leaves(t, k)[0]) for i, t in zip(subs, trees)]
        out[k] = (agreement(g, ocr), float(np.mean(s)), float(np.min(s)))
    g = leaves(z, 24)[0]
    named, out["notes"] = name_leaves(pd.Series(g, index=cards.index), x, SOUTHBOROUGH.layouts)
    out["variant"] = np.array([named[v].variant for v in g], dtype=object)
    return out


def umap_run(job: tuple[int, int]) -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.cluster import HDBSCAN

    from document_variant_discovery.cluster import tree_space
    from document_variant_discovery.maps import reduce

    dims, seed = job
    _, f, _ = load()
    x = tree_space(f)
    lab = HDBSCAN(min_cluster_size=25, min_samples=5, copy=True).fit_predict(reduce(f, dims, seed=seed, n_neighbors=15))
    z = linkage(np.stack([x[lab == k].mean(0) for k in range(lab.max() + 1)]), "average")
    return {k: np.where(lab >= 0, fcluster(z, k, "maxclust")[lab], -1) for k in KS} | {"n": int(lab.max() + 1), "none": float((lab < 0).mean())}


if __name__ == "__main__":
    from sklearn.metrics import adjusted_rand_score as ari

    from document_variant_discovery.cluster import agreement

    jobs = list(itertools.product(UMAP_DIMS, range(SEEDS)))
    with ProcessPoolExecutor(4) as pool:
        trees, umaps = pool.map(tree_run, TREE_DIMS), pool.map(umap_run, jobs)
        trees, umaps = dict(zip(TREE_DIMS, trees)), dict(zip(jobs, umaps))
    ocr, rows = load()[2], []
    now = trees[ADOPTED]["variant"]
    for d, r in trees.items():
        same = r["variant"] == now
        rows += [{"route": "tree", "dims": d, "groups": k, "agreement": r[k][0], "stability": r[k][1], "lowest": r[k][2], "variance kept": r["kept"], "same variant": same.mean() if k == 24 else np.nan} for k in KS]
        moved = pd.Series([f"{a}->{b}" for a, b in zip(now[~same], r["variant"][~same])], dtype=object).value_counts()
        print(f"tree {d}: notes {r['notes'] or 'none'}; moved {moved.to_dict()}")
    for d in UMAP_DIMS:
        runs = [umaps[d, s] for s in range(SEEDS)]
        print(f"umap {d}: clusters per seed {[r['n'] for r in runs]}, cards in no cluster {[round(r['none'], 3) for r in runs]}")
        for k in KS:
            s = [ari(a[k], b[k]) for a, b in itertools.combinations(runs, 2)]
            a = [agreement(r[k], ocr) for r in runs]
            rows.append({"route": "umap", "dims": d, "groups": k, "agreement": np.mean(a), "lowest agreement": min(a), "highest agreement": max(a), "stability": np.mean(s), "lowest": min(s)})
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    if len(sys.argv) > 1:
        table.to_csv(sys.argv[1], index=False)

"""Two routes to a cluster tree, compared on the same cards (notebook section 6.1).

  direct  Ward tree over all cards in PCA-50 space (adopted)
  umap    UMAP to 10 dimensions -> HDBSCAN -> average-linkage tree over the clusters (rejected)

Agreement: share of OCR-readable cards whose OCR layout is the most common one in their group.
Stability: adjusted Rand index between the full tree and ten 80% subsamples (direct) or between random seeds (umap).
Run:  uv run python -I scripts/experiments/umap_vs_direct_tree.py    (about 1 minute)
"""

import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")
KS = [8, 12, 16, 24]


def load():
    from document_variant_discovery.cluster import tree_space
    from document_variant_discovery.data import load_cards
    from document_variant_discovery.maps import load_features
    from document_variant_discovery.profiles.southborough import ocr_layouts

    cards = load_cards()
    f = load_features("dinov2-small", "grid").loc[cards.index].values
    return f, tree_space(f), ocr_layouts(cards)


def umap_run(seed: int) -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.cluster import HDBSCAN

    from document_variant_discovery.maps import reduce

    f, x, _ = load()
    lab = HDBSCAN(min_cluster_size=25, min_samples=5, copy=True).fit_predict(reduce(f, 10, seed=seed, n_neighbors=15))
    z = linkage(np.stack([x[lab == k].mean(0) for k in range(lab.max() + 1)]), "average")
    return {k: np.where(lab >= 0, fcluster(z, k, "maxclust")[lab], -1) for k in KS} | {"n": lab.max() + 1, "none": (lab < 0).mean()}


if __name__ == "__main__":
    from scipy.cluster.hierarchy import fcluster
    from sklearn.metrics import adjusted_rand_score as ari

    from document_variant_discovery.cluster import agreement, ward_tree

    f, x, ocr = load()
    z, rng = ward_tree(x), np.random.default_rng(0)
    subs = [np.sort(rng.choice(len(x), int(0.8 * len(x)), replace=False)) for _ in range(10)]
    trees = [ward_tree(x[i]) for i in subs]
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(umap_run, range(4)))
    print("umap route: clusters per seed", [int(r["n"]) for r in runs], "| cards in no cluster", [f"{r['none']:.1%}" for r in runs])
    print("groups | direct: agreement stability | umap: agreement stability")
    for k in KS:
        g = fcluster(z, k, "maxclust")
        d = agreement(g, ocr), np.mean([ari(g[i], fcluster(t, k, "maxclust")) for i, t in zip(subs, trees)])
        u = np.mean([agreement(r[k], ocr) for r in runs]), np.mean([ari(a[k], b[k]) for a, b in itertools.combinations(runs, 2)])
        print(f"{k:6d} | {d[0]:.3f} {d[1]:.3f} | {u[0]:.3f} {u[1]:.3f}")

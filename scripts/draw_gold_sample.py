"""Draw the cards to label by hand and write gold/sample.csv. Refuses to overwrite: the sample must not change once labelling starts.

Run from the repo root:  uv run python -I scripts/draw_gold_sample.py
"""

import pandas as pd

from document_variant_discovery import paths
from document_variant_discovery.cluster import leaves, name_leaves, tree_space, ward_tree
from document_variant_discovery.data import load_cards
from document_variant_discovery.gold import draw_sample, margin
from document_variant_discovery.maps import load_features
from document_variant_discovery.profiles import SOUTHBOROUGH as PROFILE

SIZES = {"D1": 36, "D2": 21, "D3": 42, "D5": 21, "D6": 18, "V1": 21, "V2": 21, "O": 20}      # 200 cards

if __name__ == "__main__":
    out = paths.ROOT / "gold" / "sample.csv"
    if out.exists():
        raise SystemExit(f"{out} exists already; delete it yourself if you really want a new sample")
    cards = load_cards()
    x = tree_space(load_features("dinov2-small", "grid").loc[cards.index].values)
    leaf = leaves(ward_tree(x), 24)[0]
    named, notes = name_leaves(pd.Series(leaf, index=cards.index), x, PROFILE.layouts)
    if notes:
        raise SystemExit(f"look at these leaves first: {notes}")
    cards["variant"] = [named[k].variant for k in leaf]
    cards["margin"] = margin(x, leaf, cards["variant"].to_numpy(dtype=object))
    anchors = {a for lay in PROFILE.layouts for a in lay.anchors}
    sample = draw_sample(cards, SIZES, anchors)
    out.parent.mkdir(exist_ok=True)
    sample.to_csv(out, index=False)
    print(cards.groupby("variant")["margin"].describe().round(3).to_string())
    once = sample[sample["repeat_of"].isna()]
    print(once.groupby(["predicted", "band"]).agg(cards=("card_id", "size"), weight=("weight", "first")).unstack().to_string())
    print(f"{len(once)} cards, {len(sample) - len(once)} repeats, stands for {once['weight'].sum():.0f} of {len(cards) - len(anchors)} non-anchor cards")

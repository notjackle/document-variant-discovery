"""Turn gold/sample.csv and gold/labels.jsonl into one small table that ships with the package and the notebook.

Run from the repo root once the labelling is finished:  uv run python -I scripts/export_gold.py
"""

from document_variant_discovery import paths
from document_variant_discovery.gold import load_labels
from document_variant_discovery.profiles import SOUTHBOROUGH as PROFILE

if __name__ == "__main__":
    t = load_labels(paths.ROOT / "gold")
    if len(t) != 220:
        raise SystemExit(f"only {len(t)} of 220 items are labelled")
    out = paths.ROOT / "src" / "document_variant_discovery" / "profiles" / f"{PROFILE.name}_gold.csv"
    t.reset_index()[["item", "card_id", "repeat_of", "predicted", "band", "weight", "variant", "fill", "sublabel", "seconds"]].to_csv(out, index=False)
    print(f"{out.relative_to(paths.ROOT)}: {len(t)} rows, {out.stat().st_size / 1000:.0f} kB")

"""The deliverable files: the taxonomy (JSON), and one row per card (CSV and JSON).

Columns of the per-card table:

  card_id, source, page     the scan
  variant, variant_name     which extraction schema fits
  layout, margin            the visual template, and how clearly the card belongs to its variant (0 = a tie)
  fill                      hand, typed, both or none; empty for cards in Other
  record_id                 the card that starts the record: cards with the same record_id are extracted together
  newer_copy                for a card of the outdated copy: the same card in the updated one
  review                    why a person should see this card first; empty if no reason
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from document_variant_discovery.profile import CollectionProfile

COLUMNS = ["source", "page", "variant", "variant_name", "layout", "margin", "fill", "record_id", "newer_copy", "review"]


def variant_table(cards: pd.DataFrame, profile: CollectionProfile) -> pd.DataFrame:
    """One row per variant. cards needs variant and layout."""
    counts = cards["variant"].value_counts()
    rows = [{"id": v.id, "name": v.name, "cards": int(counts.get(v.id, 0)), "share": counts.get(v.id, 0) / len(cards), "years": v.years,
             "layouts": cards.loc[cards["variant"] == v.id, "layout"].nunique(), "description": v.description} for v in profile.variants]
    return pd.DataFrame(rows).set_index("id")


def write_taxonomy(cards: pd.DataFrame, profile: CollectionProfile, examples: dict[str, list[str]], folder: Path) -> Path:
    """The variants with their fields, extraction hints, layouts and example cards."""
    table, out = variant_table(cards, profile), []
    for v in profile.variants:
        layouts = cards.loc[cards["variant"] == v.id, "layout"].value_counts()
        out.append({"id": v.id, "name": v.name, "description": v.description, "years": v.years, "cards": int(table.at[v.id, "cards"]),
                    "share": round(float(table.at[v.id, "share"]), 4), "fields": list(v.fields), "extraction_hint": v.hint,
                    "second_part_of": profile.front_of.get(v.id), "layouts": {k: int(n) for k, n in layouts.items()}, "examples": examples.get(v.id, [])})
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "taxonomy.json"
    path.write_text(json.dumps({"collection": profile.hf_dataset, "cards": len(cards), "variants": out}, ensure_ascii=False, indent=1) + "\n")
    return path


def assignments(cards: pd.DataFrame, profile: CollectionProfile) -> pd.DataFrame:
    """cards needs source, page, variant, layout, margin, fill, front, newer_copy and review."""
    out = cards.copy()
    out["variant_name"] = out["variant"].map({v.id: v.name for v in profile.variants})
    out["record_id"] = out["front"].fillna(out.index.to_series())
    out["margin"] = out["margin"].astype(float).round(3)
    return out[COLUMNS].sort_values(["source", "page"]).rename_axis("card_id")


def write(table: pd.DataFrame, profile: CollectionProfile, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    as_csv, as_json = folder / "assignments.csv", folder / "assignments.json"
    table.to_csv(as_csv)
    counts = table["variant"].value_counts()
    variants = [{"id": v.id, "name": v.name, "description": v.description, "fields": list(v.fields), "cards": int(counts.get(v.id, 0))} for v in profile.variants]
    rows = table.reset_index().astype(object)
    rows = rows.where(rows.notna() & (rows != ""), None).to_dict("records")
    body = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows)
    head = json.dumps({"collection": profile.hf_dataset, "variants": variants}, ensure_ascii=False, indent=1)
    as_json.write_text(head[:-2] + ',\n "cards": [\n' + body + "\n ]\n}\n")
    return [as_csv, as_json]

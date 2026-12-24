"""CollectionProfile: the one place for collection-specific knowledge (assumption A14).

The generic pipeline (data loading, features, clustering, evaluation) reads only from a
profile. Adapting the tool to a new collection means writing a new profile module in
document_variant_discovery/profiles/, not editing the pipeline.

What a profile must supply:
  - where the collection comes from (Hugging Face dataset id) and which column holds the coarse source split
  - a short code for each source, used in card ids
What a profile may supply (each one documented with why it exists and its measured gain):
  - variants and layouts: the approved taxonomy, and a few hand-checked anchor cards per layout
  - rules: functions that add columns (modifiers, links) from collection-specific knowledge
  - front_of, fill_of, forms, copies: which cards belong together, and how to tell how a card was filled in
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

RuleFn = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class Rule:
    """A collection-specific rule. `apply` takes the card table and returns new columns (same index)."""

    name: str
    why: str                       # the observation that motivated it
    apply: RuleFn
    measured_gain: str = "not yet measured"  # filled in from the gold-set evaluation


@dataclass(frozen=True)
class Variant:
    """A group of cards that one extraction schema fits."""

    id: str
    name: str
    description: str
    fields: tuple[str, ...]        # what the extraction schema has to ask for; one fact has one name in every variant
    years: str = ""                # the period its cards cover
    hint: str = ""                 # what an extraction prompt must be told, because the card does not say it
    tell: str = ""                 # one line for the labelling page: how a person recognises it
    key: str = ""                  # its keyboard key on the labelling page
    sublabels: tuple[tuple[str, str], ...] = ()   # (id, how to recognise it): an extra question for this variant only


@dataclass(frozen=True)
class Layout:
    """A visual template: one leaf of the tree. Several layouts can belong to one variant."""

    name: str
    variant: str                   # Variant.id
    anchors: tuple[str, ...]       # typical cards; the leaf that holds most of them gets this name


@dataclass(frozen=True)
class CollectionProfile:
    name: str
    hf_dataset: str
    source_column: str
    source_codes: dict[str, str]                 # source id -> short code used in card ids
    source_notes: dict[str, str] = field(default_factory=dict)  # what we know about each source
    variants: tuple[Variant, ...] = ()           # the taxonomy a person approved
    layouts: tuple[Layout, ...] = ()             # how the tree's leaves map onto it
    review_labels: tuple[Variant, ...] = ()      # things a person can recognise that go to review, not to a schema
    rules: tuple[Rule, ...] = ()
    front_of: dict[str, str] = field(default_factory=dict)      # variant of a second part -> variant of its front
    fill_of: dict[str, str] = field(default_factory=dict)       # variants that are always filled in the same way
    forms: tuple[str, ...] = ()                                 # printed forms, whose filling is read card by card
    copies: tuple[str, str] | None = None                       # (old copy, new copy): two sources holding the same cards
    copy_fixes: dict[str, str] = field(default_factory=dict)    # old card -> new card, corrected by a person

    def code(self, source_id: str) -> str:
        return self.source_codes[source_id]

    def apply_rules(self, cards: pd.DataFrame) -> pd.DataFrame:
        out = cards.copy()
        for rule in self.rules:
            out = out.join(rule.apply(out))
        return out

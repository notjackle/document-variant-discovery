"""Which cards a person should look at, and why.

Three checks work for any collection: the card was put in Other, its variant is unclear (a low margin), or it is the
second part of a record and its front was not found.
The rest are the profile's rules. Every check is its own yes/no column, so a reviewer sees the reason.
"""

from __future__ import annotations

import pandas as pd

from document_variant_discovery.profile import CollectionProfile

LOW_MARGIN = 0.1


def review_checks(cards: pd.DataFrame, profile: CollectionProfile, other: str = "O") -> pd.DataFrame:
    """cards needs the columns variant, margin and front (from links.fronts), plus whatever the profile's rules read."""
    generic = pd.DataFrame({
        "in Other": cards["variant"] == other,
        "unclear variant": (cards["margin"] < LOW_MARGIN) & (cards["variant"] != other),
        "no front found": cards["variant"].isin(list(profile.front_of)) & cards["front"].isna(),
    })
    return pd.concat([generic, *(rule.apply(cards) for rule in profile.rules)], axis=1)


def reasons(checks: pd.DataFrame) -> pd.Series:
    """The names of the checks that fired, joined into one text per card ("" if none did)."""
    text = pd.Series("", index=checks.index)
    for name in checks:
        text = text.where(~checks[name], text.where(text == "", text + "; ") + name)
    return text

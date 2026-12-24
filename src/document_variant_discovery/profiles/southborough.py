"""Profile for biglam/index-cards-southborough-vital-records (Southborough, MA town clerk).

Template terms and rules are added only after looking at the cards, and each one keeps
the observation that motivated it (see Rule.why).
"""

import re
from pathlib import Path

import pandas as pd

from document_variant_discovery.profile import CollectionProfile, Layout, Rule, Variant

# Printed or typed phrases that identify a layout when the OCR can read it. Checked in order; first match wins.
# Used only to CHECK and NAME clusters (an independent signal: the clusters come from the image alone).
# Handwritten death cards match nothing, because the OCR cannot read them.
OCR_LAYOUT_PATTERNS: list[tuple[str, str]] = [
    ("V2", r"next of kin|undertaker|stone marking|government stone|registration officer|date of discharge"),
    ("V1", r"veteran.?s graves reg|name of deceased|name of cemetery|branch of service|remains buried"),
    ("D6", r"date of death\b.*(?:residence|occupation|father|mother)"),
    ("D5", r"\bad?dress\b.*date of record|\b(?:fe)?male\b.*\bad?dress\b"),
    ("D3", r"\bdied\s*:"),                                # wording of about 1940-1969
    ("D4", r"\bdeath\b.*\b(?:date|place|age)\s*:"),       # wording of about 1970-2000
]


def ocr_layout(text: str) -> str | None:
    """The layout named by the card's readable printed/typed words, or None if the OCR can't tell."""
    flat = " ".join(text.lower().split())
    return next((name for name, pat in OCR_LAYOUT_PATTERNS if re.search(pat, flat)), None)


def ocr_layouts(cards: pd.DataFrame) -> pd.Series:
    return cards["ocr_text"].map(ocr_layout).rename("ocr_layout")


# The fields use one name per fact, whatever the card calls it, so records from different variants can be merged.
# "Color" is race, "condition" is marital status, and the ADDRESS line of D5 is residence.
VARIANTS = (
    Variant("D1", "Handwritten register card", "\"Vol. N - Deaths - Page N\" header on a ruled card. Some layouts hold the whole record; others continue on the next card (D2).",
            ("name", "maiden name", "date of death", "place of death", "age", "sex", "race", "marital status", "residence", "occupation", "birthplace", "cause of death", "place of burial",
             "father's name", "mother's name", "father's birthplace", "mother's birthplace", "date of record", "register volume and page"),
            years="1850-1939", hint="A name in brackets after a woman's name is her maiden name. Ditto marks repeat the line above.",
            tell="Headed \"Vol. / Deaths / Page\", with the person's name.", key="1",
            sublabels=(("list", "Sex on its own line, down the card"), ("column", "Sex at the top right"))),
    Variant("D2", "Handwritten continuation card", "The rest of the D1 card before it: parents and date of record. Carries no name of the deceased.",
            ("father's name", "mother's name", "father's birthplace", "mother's birthplace", "date of record"),
            years="1850-1939", hint="\"M. N. of Mother\", or just \"M.\", means the mother's maiden name.",
            tell="No name of the deceased. Only parents or date of record.", key="2"),
    Variant("D3", "Typed short card", "Four or five typed lines. Worded Died / In / Age until 1970, Date / Place / Age after.",
            ("name", "maiden name", "date of death", "place of death", "age", "sex", "race", "date of record", "card number", "register volume and page"),
            years="1941-2000", hint="Until the early 1960s, sex and race are two letters after the name, with no label (\"F W\"). A name in brackets is a maiden name.",
            tell="Name, date, place, age. No address, no parents.", key="3"),
    Variant("D5", "Printed record with address", "Computer-printed capitals, with an ADDRESS line.",
            ("name", "date of death", "place of death", "age", "sex", "residence", "date of record", "card number"),
            years="2000-2015", hint="The ADDRESS line is the person's home, not the place of death.",
            tell="In capitals, with an ADDRESS line.", key="5"),
    Variant("D6", "Typed full record", "Full typed record on a ruled \"Vol. 4\" card, parents and cause of death included.",
            ("name", "maiden name", "date of death", "place of death", "age", "sex", "race", "marital status", "residence", "occupation", "birthplace", "cause of death", "place of burial",
             "father's name", "mother's name", "father's birthplace", "mother's birthplace", "register volume and page", "date at the bottom"),
            years="1949-1952", hint="\"Birthplace\" can appear three times: for the person, the father and the mother, in that order. The date at the bottom has no label; it is probably the burial or the record date.",
            tell="Also has occupation, parents, cause of death, burial.", key="6"),
    Variant("V1", "Veteran's grave registration, front", "Printed form, fields 1-8.",
            ("name", "date of birth", "date of death", "cause of death", "place of burial", "date of burial", "grave location", "earlier burial place", "war", "branch of service", "military unit",
             "veteran organisation", "grave marker", "key number"),
            years="about 1935-2006", hint="\"Not Here\" on the cemetery line means no grave was found; it is not a place. The \"Born\" line may hold a place instead of a date.",
            tell="Printed form, fields 1 to 8, with the name.", key="7"),
    Variant("V2", "Veteran's grave registration, back", "Printed form, fields 9-19. Carries no name; always follows its front.",
            ("next of kin", "undertaker", "type of stone", "government stone", "reporting organisation", "decorations", "date of enlistment", "date of discharge", "service number", "remarks", "registration officer"),
            years="about 1935-2006", hint="Often empty: check `fill` before sending it to extraction.",
            tell="Printed form, fields 9 to 19, no name field.", key="8"),
    Variant("O", "Other, needs review", "Not one of the forms above: recycled form backs, letters, overlapping cards, covers.", (),
            tell="Letter, other form, cover, two cards, or a covered card.", key="0"),
)

# Recognisable, but too few for a schema: these go to a person.
REVIEW_LABELS = (
    Variant("BIRTH", "Birth record", "A birth filed in the death index. A death schema would turn the birth date into a death date.", (),
            tell="Date of birth and parents, no death.", key="9"),
)

# One leaf of the tree per layout. The anchors are the five most typical cards of each leaf; the leaf samples were
# checked by eye. A leaf is named by a vote of the anchors inside it, so a card moving between leaves is harmless.
LAYOUTS = (
    Layout("list layout, mostly Vol. 1", "D1", ("death-02371", "death-00561", "death-01687", "death-00436", "death-06590")),
    Layout("list layout, mostly Vol. 2-4", "D1", ("death-02604", "death-06604", "death-01107", "death-04129", "death-03822")),
    Layout("column layout, 1850-52", "D1", ("death-04773", "death-06265", "death-05526", "death-04749", "death-00347")),
    Layout("column layout, mostly Vol. 2", "D1", ("death-03980", "death-04752", "death-01299", "death-02039", "death-06672")),
    Layout("column layout, mostly Vol. 3", "D1", ("death-00465", "death-05466", "death-05618", "death-06482", "death-00361")),
    Layout("typed on ruled card, 1950-60", "D3", ("death-06705", "death-00994", "death-02697", "death-00942", "death-02841")),
    Layout("form front, sparse, older wars", "V1", ("vet_dpw-00430", "vet_dpw-00426", "vet_dpw-00316", "vet_dpw-00314", "vet_dpw-00155")),
    Layout("form front, fuller", "V1", ("vet_dpw-01117", "vet_dpw-00618", "vet_dpw-01201", "vet_dpw-00508", "vet_dpw-01041")),
    Layout("form back, handwritten", "V2", ("vet_dpw-00764", "vet_dpw-00709", "vet_dpw-00641", "vet_dpw-01110", "vet_dpw-01172")),
    Layout("form back, empty or nearly", "V2", ("vet_dpw-00275", "vet_dpw-00333", "vet_dpw-00315", "vet_dpw-01154", "vet_dpw-01114")),
    Layout("form back, mostly typed", "V2", ("vet_dpw-00036", "vet_dpw-00152", "vet_dpw-01238", "vet_dpw-00114", "vet_dpw-00401")),
    Layout("form backs, letters, overlaps", "O", ("death-00635", "death-06093", "death-04165", "death-04248", "death-03426")),
    Layout("typed full record, 1949-52", "D6", ("death-03816", "death-00860", "death-03789", "death-02823", "death-06614")),
    Layout("continuation, one or two lines", "D2", ("death-03889", "death-05356", "death-05121", "death-00707", "death-01159")),
    Layout("continuation, lighter labels", "D2", ("death-06476", "death-02671", "death-05216", "death-01334", "death-00149")),
    Layout("continuation, bolder labels", "D2", ("death-02759", "death-04260", "death-04000", "death-02450", "death-05553")),
    Layout("small card, straight, 1965-79", "D3", ("death-06025", "death-00384", "death-04576", "death-06293", "death-00597")),
    Layout("small card, tilted, 1963-79", "D3", ("death-01263", "death-01563", "death-01881", "death-06690", "death-06903")),
    Layout("hole-punched card, 1985-87", "D3", ("death-03757", "death-03835", "death-00634", "death-04571", "death-05257")),
    Layout("round-cornered card, 1971-74", "D3", ("death-00958", "death-05417", "death-05362", "death-04173", "death-04213")),
    Layout("printed capitals, 2001-15", "D5", ("death-02447", "death-00179", "death-05928", "death-06029", "death-02008")),
    Layout("typed 'DEATHS', 1941-63", "D3", ("death-04327", "death-06318", "death-00690", "death-02443", "death-06553")),
    Layout("typed, wide spacing, 1996-2000", "D3", ("death-06574", "death-01478", "death-04511", "death-02857", "death-04581")),
    Layout("typed, compact, 1961-95", "D3", ("death-01649", "death-01905", "death-02285", "death-06661", "death-02685")),
)

def filed_in_wrong_index(cards: pd.DataFrame) -> pd.DataFrame:
    veteran_index, veteran_form = cards["source"] != "death", cards["variant"].isin(["V1", "V2"])
    return pd.DataFrame({"filed in the wrong index": (veteran_index != veteran_form) & (cards["variant"] != "O")})


def two_cards_in_scan(cards: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"may show two cards": cards["width"] / cards["height"] < 0.85})


def birth_record(cards: pd.DataFrame) -> pd.DataFrame:
    answers = pd.read_csv(Path(__file__).with_name("southborough_headers.csv"), comment="#").set_index("card_id")
    births = answers.index[answers["record"] == "birth"]
    return pd.DataFrame({"birth record": cards.index.isin(births)}, index=cards.index)


RULES = (
    Rule("birth record", "Some births were filed in the death index. The whole-card features cannot see them: the card and the handwriting "
         "are the same as D1, and shrinking the card to 448 pixels and averaging it over a coarse grid all but erases the heading. "
         "A smaller tool could probably read it from a crop of the top line, for example TrOCR, or DINOv2 on the crop with a simple "
         "classifier; these are not tested (notebook, section 12.3). A Claude model read the top half of every D1 card instead: it needed no "
         "setup or training, cost $6.32 once, and also checks the heading against the fields. The answers are stored.", birth_record,
         "found all 12 births that had been found by eye, and no others; the margin finds none of them"),
    Rule("filed in the wrong index", "A letter and an American Legion form in the veteran index landed in D1, and a blank cover in D2. "
         "The index a card comes from is known, so a mismatch with its variant is free to check.", filed_in_wrong_index,
         "flags 3 cards, all of them one-offs; the margin finds one of the three"),
    Rule("may show two cards", "Two typed cards were sometimes scanned one above the other, and extraction would lose one person. "
         "One card is about 1.5 times as wide as it is tall, so two stacked cards are about 0.75.", two_cards_in_scan,
         "flags 4 cards outside Other: both double scans and two one-offs"),
)

PROFILE = CollectionProfile(
    name="southborough",
    variants=VARIANTS,
    layouts=LAYOUTS,
    review_labels=REVIEW_LABELS,
    rules=RULES,
    front_of={"D2": "D1", "V2": "V1"},
    # Checked on the hand-labelled cards: 137 of 138 are filled in as their variant says (the exception is a typed card
    # with a handwritten addition). The veteran forms hold every mix, so they are read one by one (document_variant_discovery/fill.py).
    fill_of={"D1": "hand", "D2": "hand", "D3": "typed", "D5": "typed", "D6": "typed"},
    forms=("V1", "V2"),
    copies=("vet_clerk", "vet_dpw"),
    # The matching compares where the ink sits. These two were rewritten from scratch (handwriting in the old copy,
    # typing in the new one), so nothing lines up. Found by reading the names of all 172 pairs.
    copy_fixes={"vet_clerk-00008": "vet_dpw-00049", "vet_clerk-00190": "vet_dpw-00564"},
    hf_dataset="biglam/index-cards-southborough-vital-records",
    source_column="source_id",
    source_codes={
        "death-index-cards-1850-2015": "death",
        "veteran-card-index-dpw": "vet_dpw",
        "veteran-grave-registration-card-index-ocr": "vet_clerk",
    },
    source_notes={
        "death-index-cards-1850-2015": "Death Index Cards, 1850-2015 (7,035 cards)",
        "veteran-card-index-dpw": "Veteran Grave Registration Card Index, updated DPW (public works) copy (1,281 cards)",
        "veteran-grave-registration-card-index-ocr": "Veteran Grave Registration Card Index, outdated clerk's copy (345 cards)",
    },
)

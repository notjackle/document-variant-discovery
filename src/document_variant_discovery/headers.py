"""Read the heading of a card with a Claude model: is it a death record, a birth record, or something else?

Used to find births that were filed in the death index. The whole-card features cannot see them: the card and the
handwriting are the same as D1, and shrinking the card to 448 pixels and averaging it over a coarse grid all but
erases the heading. A smaller tool could probably read it from a crop of the top line, for example a handwriting
reader such as TrOCR, or DINOv2 on the crop with a simple classifier. These are not tested (notebook, section 12.3).
Claude was used because it needed no setup or training, cost $6.32 once, and also checks the heading against the
fields. The answers are cached, so the notebook never needs an API key.
"""

from __future__ import annotations

import base64
import io

from document_variant_discovery.data import load_thumb

MODEL = "claude-opus-5-6"
PRICES = {  # dollars per million tokens (input, output), list price on 2026-12-10; the Batch API costs half
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
TOP = 0.5            # the part of the card that is sent: the heading and the first lines
RECORDS = ("death", "birth", "marriage", "other", "unreadable")

PROMPT = """This is the top half of a handwritten index card from a town clerk's register of vital records.
Say what kind of record the card is.

- heading: the word or words written as the card's title, usually centred on the top line between a volume \
and a page number (for example "Deaths" or "Births"). Copy it as written. Use "" if there is no title.
- record: what the card records, judged from the heading and the lines below it together. A death card gives a \
date or place of death, an age or a cause. A birth card gives a date of birth with no death, and names the \
parents. A death card may also mention a birthplace or parents; it is still a death.
- agree: false if the heading says one kind of record and the lines below say another, otherwise true."""

SCHEMA = {
    "type": "object",
    "properties": {
        "heading": {"type": "string"},
        "record": {"type": "string", "enum": list(RECORDS)},
        "agree": {"type": "boolean"},
    },
    "required": ["heading", "record", "agree"],
    "additionalProperties": False,
}


def crop_bytes(card_id: str) -> bytes:
    im = load_thumb(card_id)
    buf = io.BytesIO()
    im.crop((0, 0, im.width, round(im.height * TOP))).save(buf, "JPEG", quality=88)
    return buf.getvalue()


def request(card_id: str, model: str = MODEL) -> dict:
    """The parameters of one API request (the same for single calls and for a batch)."""
    image = {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(crop_bytes(card_id)).decode()}
    return {
        "model": model,
        "max_tokens": 2000,
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": [{"type": "image", "source": image}, {"type": "text", "text": PROMPT}]}],
    }


def cost(model: str, tokens_in: float, tokens_out: float, batch: bool) -> float:
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6 * (0.5 if batch else 1)

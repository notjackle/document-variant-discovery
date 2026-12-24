"""Read the heading of every D1 card with a Claude model, through the Batch API (half price).

  uv run --with anthropic python -I scripts/read_headers.py submit [model]    sends the cards; costs money
  uv run --with anthropic python -I scripts/read_headers.py collect [model]   waits, then saves the answers
  uv run python -I scripts/read_headers.py export                             ships the unusual answers with the profile

Needs ANTHROPIC_API_KEY in the environment, or a file with it named in ANTHROPIC_ENV_FILE.
Batch ids are saved in data/headers/, so a second `submit` never pays twice for the same cards.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from document_variant_discovery import paths
from document_variant_discovery.headers import MODEL, PROMPT, cost, request
from document_variant_discovery.profiles import SOUTHBOROUGH as PROFILE

OUT = paths.DATA / "headers"            # batch ids and other working files, not in git
ANSWERS = paths.ROOT / "model_answers"   # paid for once, so kept in git
MAX_BATCH_BYTES = 25_000_000     # the API accepts 256 MB, but a slow connection times out on large uploads


def load_key() -> None:
    source = os.environ.get("ANTHROPIC_ENV_FILE")
    if os.environ.get("ANTHROPIC_API_KEY") or not source:
        return
    for line in Path(source).read_text().splitlines():
        name, _, value = line.removeprefix("export ").partition("=")
        if name.strip() == "ANTHROPIC_API_KEY" and value.strip():
            os.environ["ANTHROPIC_API_KEY"] = value.strip().strip("'\"")


def submit(client, model: str, ids: list[str]) -> None:
    book = OUT / f"batches-{model}.json"
    if book.exists():
        raise SystemExit(f"{book} exists: these cards were already sent. Use `collect`.")
    with ThreadPoolExecutor(6) as pool:
        requests = list(pool.map(lambda i: {"custom_id": i, "params": request(i, model)}, ids))
    parts, size = [[]], 0
    for r in requests:
        n = len(json.dumps(r))
        if size + n > MAX_BATCH_BYTES:
            parts.append([])
            size = 0
        parts[-1].append(r)
        size += n
    sent: list[str] = []
    for part in parts:
        sent.append(client.messages.batches.create(requests=part).id)
        book.write_text(json.dumps({"model": model, "prompt": PROMPT, "batches": sent}))   # after every part, so none is lost
        print(f"sent {len(part)} cards", flush=True)


def collect(client, model: str) -> None:
    rows, tokens = [], [0, 0]
    for batch_id in json.loads((OUT / f"batches-{model}.json").read_text())["batches"]:
        while client.messages.batches.retrieve(batch_id).processing_status != "ended":
            time.sleep(15)
        for r in client.messages.batches.results(batch_id):
            row = {"card_id": r.custom_id, "problem": None}
            if r.result.type != "succeeded":
                row["problem"] = r.result.type
            else:
                m = r.result.message
                tokens[0] += m.usage.input_tokens
                tokens[1] += m.usage.output_tokens
                if m.stop_reason == "end_turn":
                    row |= json.loads(next(b.text for b in m.content if b.type == "text"))
                else:
                    row["problem"] = m.stop_reason
            rows.append(row)
    t = pd.DataFrame(rows).set_index("card_id").sort_index()
    ANSWERS.mkdir(exist_ok=True)
    t.to_csv(ANSWERS / f"headers-{model}.csv")
    print(f"{model}: {len(t)} cards, {t['problem'].notna().sum()} without an answer, cost ${cost(model, *tokens, batch=True):.2f}")
    print(t["record"].value_counts(dropna=False).to_string())


def export() -> None:
    """The notebook needs only the unusual answers, so the file that ships with the profile lists just those."""
    t = pd.read_csv(ANSWERS / f"headers-{MODEL}.csv", keep_default_na=False).set_index("card_id")
    odd = t[(t["record"] != "death") | (t["agree"].astype(str) != "True") | (t["problem"] != "")]
    out = paths.ROOT / "src" / "document_variant_discovery" / "profiles" / f"{PROFILE.name}_headers.csv"
    head = f"# {len(t)} D1 cards were read by {MODEL}. Those not listed are death records with a heading that agrees.\n"
    out.write_text(head + odd[["heading", "record", "agree"]].to_csv())
    print(f"{len(t)} read, {len(odd)} unusual -> {out.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    action, model = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else MODEL)
    if action == "export":
        export()
        raise SystemExit
    import anthropic

    load_key()
    OUT.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic(max_retries=4)
    if action == "submit":
        t = pd.read_parquet(paths.DATA / "variants.parquet")
        submit(client, model, t.index[t["variant"] == "D1"].tolist())
    elif action == "collect":
        collect(client, model)
    else:
        raise SystemExit(__doc__)

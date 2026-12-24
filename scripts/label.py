"""Labelling page for the hand-checked reference set. Runs on this machine only.

Run from the repo root:  uv run python -I scripts/label.py [--port 8892] [--gold gold]
Then open http://127.0.0.1:8892/. Stop with Ctrl-C and start again at any time: it resumes at the first unlabelled card.

Every answer is appended to gold/labels.jsonl at once. Going back and saving again adds a line, and the last one counts.
The page never receives the tool's own prediction, the card id or whether a card is a repeat, so labelling is blind.
"""

import argparse
import json
import os
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from document_variant_discovery import paths
from document_variant_discovery.data import load_cards, thumb_path
from document_variant_discovery.profiles import SOUTHBOROUGH as PROFILE

PAGE = Path(__file__).with_name("label.html")
FILLS = [
    {"id": "hand", "key": "h", "name": "Handwritten"},
    {"id": "typed", "key": "t", "name": "Typed or printed"},
    {"id": "both", "key": "m", "name": "A mix of both"},
    {"id": "none", "key": "n", "name": "Nothing filled in"},
]
SUBLABEL_KEYS = ["l", "c", "j", "k"]


class Store:
    def __init__(self, gold: Path):
        self.sample = pd.read_csv(gold / "sample.csv").set_index("item")
        self.path, self.lock, self.answers = gold / "labels.jsonl", threading.Lock(), {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if self.sample["card_id"].get(row["item"]) != row["card_id"]:
                        raise SystemExit(f"{self.path} does not belong to this sample.csv")
                    self.answers[row["item"]] = row

    def save(self, a: dict) -> None:
        item = a["item"]
        row = {"item": item, "card_id": self.sample["card_id"][item], **{k: a[k] for k in ("variant", "fill", "sublabel", "unsure", "note", "seconds")},
               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with self.lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.answers[item] = row


def guide() -> list[dict]:
    """The answers on offer, with example cards for every layout (anchors, which are never in the sample)."""
    out = []
    for v in (*PROFILE.variants, *PROFILE.review_labels):
        lays = [lay for lay in PROFILE.layouts if lay.variant == v.id]
        examples = [{"id": a, "caption": lay.name} for i in range(2) for lay in lays for a in lay.anchors[i:i + 1]]
        out.append({"id": v.id, "name": v.name, "tell": v.tell, "key": v.key, "examples": examples[:max(4, len(lays))],
                    "sublabels": [{"id": i, "name": i.capitalize(), "tell": t, "key": k} for (i, t), k in zip(v.sublabels, SUBLABEL_KEYS)]})
    return out


def check(a: object, n_items: int, variants: dict[str, dict]) -> str | None:
    """Return what is wrong with an answer, or None."""
    if not isinstance(a, dict) or type(a.get("item")) is not int or not 1 <= a["item"] <= n_items:
        return "unknown card"
    if a.get("variant") not in variants:
        return "choose a type"
    if a.get("fill") not in {f["id"] for f in FILLS}:
        return "choose how it is filled in"
    subs = {s["id"] for s in variants[a["variant"]]["sublabels"]}
    if (a.get("sublabel") not in subs) if subs else (a.get("sublabel") is not None):
        return "choose the layout"
    if type(a.get("unsure")) is not bool or not isinstance(a.get("note"), str) or len(a["note"]) > 500:
        return "bad note"
    if type(a.get("seconds")) not in (int, float) or not 0 <= a["seconds"] < 1e6:
        return "bad time"
    return None


def make_handler(store: Store, cards: pd.DataFrame, port: int):
    kinds = guide()
    variants = {v["id"]: v for v in kinds}
    examples = {e["id"] for v in kinds for e in v["examples"]}
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, kind: str = "application/json", cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def fail(self, code: int, text: str) -> None:
            self.reply(code, json.dumps({"error": text}).encode())

        def card_of(self, item: str) -> str | None:
            return store.sample["card_id"].get(int(item)) if item.isdigit() else None

        def do_GET(self) -> None:
            if self.headers.get("Host") not in hosts:
                return self.fail(403, "open the page on 127.0.0.1")
            parts = self.path.split("?")[0].strip("/").split("/")
            if parts == [""]:
                return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if parts == ["state"]:
                keep = ("variant", "fill", "sublabel", "unsure", "note")
                state = {"total": len(store.sample), "kinds": kinds, "fills": FILLS, "answers": {i: {k: r[k] for k in keep} for i, r in store.answers.items()}}
                return self.reply(200, json.dumps(state).encode())
            if len(parts) == 2 and parts[0] in ("card", "full") and self.card_of(parts[1]):
                return self.reply(200, self.image(self.card_of(parts[1]), parts[0] == "full"), "image/jpeg")
            if len(parts) == 2 and parts[0] == "example" and parts[1] in examples:
                return self.reply(200, thumb_path(parts[1]).read_bytes(), "image/jpeg", "max-age=86400")
            self.fail(404, "not found")

        def image(self, card_id: str, full: bool) -> bytes:
            if not full:
                return thumb_path(card_id).read_bytes()
            row = cards.loc[card_id]
            table = pq.ParquetFile(paths.RAW / row["raw_file"]).read_row_group(int(row["raw_row_group"]), columns=["image"])
            return table.column("image")[int(row["raw_row_in_group"])].as_py()["bytes"]

        def do_POST(self) -> None:
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json" or self.path != "/label":
                return self.fail(403, "not allowed")
            try:
                answer = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10_000)))
            except ValueError:
                return self.fail(400, "not JSON")
            problem = check(answer, len(store.sample), variants)
            if problem:
                return self.fail(400, problem)
            try:
                store.save(answer)
            except OSError as e:
                return self.fail(500, f"could not write the file: {e.strerror}")
            self.reply(200, json.dumps({"done": len(store.answers)}).encode())

        def log_message(self, *args) -> None:
            pass

    return Handler


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8892)
    ap.add_argument("--gold", type=Path, default=paths.ROOT / "gold")
    args = ap.parse_args()
    store = Store(args.gold)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, load_cards(), args.port))
    print(f"labelling page: http://127.0.0.1:{args.port}/   {len(store.answers)} of {len(store.sample)} done, saving to {store.path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")

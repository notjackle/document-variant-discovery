"""Keep the notebook in step with the repo.

  uv run python -I scripts/notebook.py sync   copy src/document_variant_discovery/*.py into the notebook's %%writefile cells
  uv run python -I scripts/notebook.py run    execute our cells and save their outputs

The first cells hold the task and the data loading. They are never executed or changed here,
so their text and outputs stay as they are (metadata.original = true).
`run` saves outputs by cell id into the latest file on disk, so edits made in the browser
while it runs are kept.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks" / "document-variant-discovery.ipynb"
PACKAGE = "document_variant_discovery"
SRC = REPO / "src" / PACKAGE
MODULES = [
    "__init__.py", "paths.py", "profile.py", "profiles/__init__.py", "profiles/southborough.py",
    "data.py", "sheets.py", "features.py", "maps.py", "cluster.py", "gold.py", "review.py", "headers.py", "fill.py", "links.py", "output.py", "infer.py",
    "profiles/southborough_gold.csv", "profiles/southborough_headers.csv", "profiles/southborough_fill.csv",
]


def module_id(name: str) -> str:
    return "mod-" + name.removesuffix(".py").replace(".csv", "").replace("/", "-").strip("_")


def sync() -> None:
    nb = nbf.read(NB, as_version=4)
    have = {c["id"]: c for c in nb.cells}
    after = next(i for i, c in enumerate(nb.cells) if c["id"] == "code-dirs")
    for name in MODULES:
        if not (SRC / name).exists():
            continue
        text = f"%%writefile {PACKAGE}/{name}\n" + (SRC / name).read_text().rstrip("\n")
        if module_id(name) in have:
            have[module_id(name)].source = text
            after = next(i for i, c in enumerate(nb.cells) if c["id"] == module_id(name))
        else:
            cell = nbf.v4.new_code_cell(text, id=module_id(name), metadata={"jupyter": {"source_hidden": True}})
            nb.cells.insert(after + 1, cell)
            after += 1
    nbf.write(nb, NB)


def run() -> None:
    nb = nbf.read(NB, as_version=4)
    work = copy.deepcopy(nb)
    work.cells = [c for c in work.cells if not c.metadata.get("original")]
    client = NotebookClient(work, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}})
    error = None
    try:
        client.execute()
    except Exception as e:  # save what ran, then report
        error = e
    done = {c["id"]: c for c in work.cells if c.cell_type == "code"}
    latest = nbf.read(NB, as_version=4)
    for c in latest.cells:
        ran = done.get(c["id"])
        if ran is not None and ran.source == c.source:
            c.outputs, c.execution_count = ran.outputs, ran.execution_count
    nbf.write(latest, NB)
    print(f"saved {NB.name}: {NB.stat().st_size / 1e6:.1f} MB")
    if error:
        sys.exit(str(error)[-3000:])


if __name__ == "__main__":
    {"sync": sync, "run": run}[sys.argv[1]]()

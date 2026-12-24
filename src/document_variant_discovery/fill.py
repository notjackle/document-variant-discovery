"""How a printed form is filled in: typed, handwritten, both, or not at all.

Every card of a form variant carries the same printed text, so what someone added is what is left after removing it.
  form_template    the printed form: the median of the example cards, after lining them up
  added_ink        a card's ink that is not part of the form (tries the card upside down as well)
  cut_words        one small picture per added word
  ensure_words     reads every form card once: its added ink, its words and their DINOv2 features (cached)
  read_fill        a simple classifier, trained on the words of a few labelled cards, then one answer per card

Words are judged one at a time on purpose. DINOv2 looks at the whole picture, so inside a typed card it takes a
single handwritten word for typing.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from document_variant_discovery import paths
from document_variant_discovery.data import load_thumb

W, H = 1008, 672                 # every card is resized to this
WORD_W, WORD_H = 126, 42         # size of a word picture; longer words give several
EMPTY = 250                      # fewer added pixels than this means nothing was filled in
SURE = 0.9                       # how sure the classifier must be to call one word handwritten on a typed card
MIXED = 3                        # this many surely typed words make a handwritten card "both"


def load_examples(profile_name: str) -> pd.DataFrame:
    """Form cards labelled by eye (card_id, variant, fill): they give the templates and train the word classifier."""
    return pd.read_csv(Path(__file__).with_name("profiles") / f"{profile_name}_fill.csv", comment="#").set_index("card_id")


def grey(card_id: str) -> np.ndarray:
    im = load_thumb(card_id).convert("L").resize((W, H), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255


def ink(g: np.ndarray) -> np.ndarray:
    """0 = bare paper, 1 = black. The paper's own brightness is divided out."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    small = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((W // 4, H // 4)), dtype=np.float32) / 255
    paper = Image.fromarray(gaussian_filter(maximum_filter(small, 9), 4)).resize((W, H), Image.Resampling.BILINEAR)
    return np.clip(1 - g / np.maximum(np.asarray(paper), 0.05), 0, 1)


def line_up(a: np.ndarray, form: np.ndarray, reach: int = 40) -> tuple[tuple[int, int], float]:
    """The shift (rows, columns) that best moves a onto the form, and how well they then match."""
    match = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(form) * np.conj(np.fft.rfft2(a)), s=a.shape))
    near = match[H // 2 - reach : H // 2 + reach + 1, W // 2 - reach : W // 2 + reach + 1]
    y, x = np.unravel_index(near.argmax(), near.shape)
    return (int(y) - reach, int(x) - reach), float(near.max())


def form_template(card_ids: list[str]) -> np.ndarray:
    inks = [ink(grey(c)) for c in card_ids]
    form = inks[0]
    for _ in range(2):
        form = np.median(np.stack([np.roll(a, line_up(a, form)[0], (0, 1)) for a in inks]), axis=0)
    return form


def added_ink(card_id: str, form: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """(the card lined up with the form, a mask of the added ink, whether the card was upside down)."""
    from scipy.ndimage import maximum_filter

    g = grey(card_id)
    tries = [(line_up(ink(v), form), v, turned) for v, turned in ((g, False), (g[::-1, ::-1], True))]
    (shift, _), g, turned = max(tries, key=lambda t: t[0][1])
    g = np.roll(g, shift, (0, 1))
    added = (ink(g) > 0.22) & ~(maximum_filter(form, 7) > 0.12)
    added[:12] = added[-12:] = added[:, :12] = added[:, -12:] = False
    return g, added, turned


def cut_words(g: np.ndarray, added: np.ndarray) -> list[np.ndarray]:
    from scipy.ndimage import binary_dilation, find_objects, label

    g = np.clip(g / np.percentile(g, 90), 0, 1)
    blobs, _ = label(binary_dilation(added, np.ones((5, 17))))      # joins the letters of a word
    out = []
    for k, box in enumerate(find_objects(blobs), 1):
        ys, xs = np.nonzero(added[box] & (blobs[box] == k))
        if len(ys) < 40 or np.ptp(ys) < 7:                          # specks, and slivers of a dotted line
            continue
        top, left, width = box[0].start + (ys.min() + ys.max()) // 2 - WORD_H // 2, box[1].start + xs.min(), np.ptp(xs) + 1
        if width <= WORD_W:
            starts = [left + (width - WORD_W) // 2]
        else:
            starts = np.linspace(left, left + width - WORD_W, int(np.ceil(width / WORD_W))).astype(int)
        for x in starts:
            y, x = int(np.clip(top, 0, H - WORD_H)), int(np.clip(x, 0, W - WORD_W))
            if added[y : y + WORD_H, x : x + WORD_W].sum() >= 40:
                out.append((g[y : y + WORD_H, x : x + WORD_W] * 255).astype(np.uint8))
    return out


def embed_words(words: np.ndarray, batch_size: int = 256) -> np.ndarray:
    import torch

    from document_variant_discovery.features import IMAGENET_MEAN, IMAGENET_STD, load_dino

    model, device = load_dino()
    mean, std = (torch.tensor(v)[None, :, None, None] for v in (IMAGENET_MEAN, IMAGENET_STD))
    out = []
    with torch.no_grad():
        for i in range(0, len(words), batch_size):
            x = torch.from_numpy(words[i : i + batch_size][:, None]).float() / 255
            x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear").repeat(1, 3, 1, 1)
            h = model(pixel_values=((x - mean) / std).to(device), interpolate_pos_encoding=True).last_hidden_state
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def ensure_words(form_of: pd.Series, examples: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """form_of: the form variant of every card to read. examples: labelled cards with a `variant` column, which also
    give the templates. Returns two tables:
      per card   added ink (pixels), and whether it matches the form better upside down
      words      card number, picture and features of each word; plus `ink`, a small map of each card's added ink"""
    out = paths.FEATURES / "form_words.npz"
    if out.exists():
        d = dict(np.load(out, allow_pickle=False))
        if "ink" in d and set(form_of.index) <= set(d["card_id"]):
            per_card = pd.DataFrame({"added": d["added"], "upside_down": d["upside_down"]}, index=pd.Index(d["card_id"].astype(object), name="card_id"))
            return per_card, {k: d[k] for k in ("card", "picture", "x", "ink")}
    from scipy.ndimage import gaussian_filter

    t0 = time.time()
    forms = {v: form_template(list(e.index)) for v, e in examples.groupby("variant")}

    def one(item):
        g, added, turned = added_ink(item[0], forms[item[1]])
        small = gaussian_filter(added.astype(np.float32), 4)[::8, ::8]
        return int(added.sum()), turned, cut_words(g, added), (small * 255).astype(np.uint8)

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, form_of.items()))
    pictures = np.stack([w for r in rows for w in r[2]])
    d = {"card_id": np.array(form_of.index, dtype=str), "added": np.array([r[0] for r in rows]), "upside_down": np.array([r[1] for r in rows]),
         "card": np.repeat(np.arange(len(rows)), [len(r[2]) for r in rows]), "picture": pictures, "x": embed_words(pictures),
         "ink": np.stack([r[3] for r in rows])}
    paths.FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez(out, **d)
    print(f"read {len(pictures):,} words on {len(rows):,} cards in {time.time() - t0:.0f}s")
    return ensure_words(form_of, examples)


def _classifier():
    import warnings

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")      # newer versions rename C
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500))


def word_scores(per_card: pd.DataFrame, words: dict, fill: pd.Series, folds: int = 0) -> np.ndarray:
    """P(handwritten) of every word. Trained on the words of example cards that are all typed or all handwritten.
    With folds > 0, the words of each example card are scored by a classifier that never saw that card."""
    label = per_card.index.to_series().map(fill).to_numpy(dtype=object)[words["card"]]
    x, train = words["x"].astype(np.float32), np.isin(label.astype(str), ["typed", "hand"])
    p = _classifier().fit(x[train], label[train] == "hand").predict_proba(x)[:, 1]
    if folds:
        fold = pd.Series(np.arange(len(fill)) % folds, index=fill.sample(frac=1, random_state=0).index)
        f = per_card.index.to_series().map(fold).to_numpy()[words["card"]]
        for k in range(folds):
            t = train & (f != k)
            p[f == k] = _classifier().fit(x[t], label[t] == "hand").predict_proba(x[f == k])[:, 1]
    return p


def read_fill(per_card: pd.DataFrame, words: dict, p: np.ndarray) -> pd.DataFrame:
    """One answer per card, from its words' scores."""
    g = pd.DataFrame({"card": words["card"], "p": p}).groupby("card")["p"]
    t = pd.DataFrame({"words": g.size(), "hand": g.mean(), "sure_hand": g.agg(lambda s: (s > SURE).sum()), "sure_typed": g.agg(lambda s: (s < 1 - SURE).sum())})
    t = t.reindex(range(len(per_card)), fill_value=0).set_axis(per_card.index)
    typed = t["hand"] <= 0.5
    t["fill"] = np.select(
        [(per_card["added"] < EMPTY) | (t["words"] == 0), typed & (t["sure_hand"] > 0), typed, t["sure_typed"] >= MIXED], ["none", "both", "typed", "both"], "hand")
    return t

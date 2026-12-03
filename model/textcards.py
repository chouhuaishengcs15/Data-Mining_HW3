"""Wine knowledge cards for semantic / text-embedding recommendation (no LLM generation).

Two card sets with the same line layout, so that only the data processing differs:
    raw        P1 wines.csv values as they are (raw Elaborate string, raw Harmonize, exact ABV)
    processed  P2's card (wine_kg.wine_card on the normalized attributes): style + blend family,
               merged food names + food groups, ABV level

Removed from BOTH sets, to keep the comparison about wine metadata only:
    - the "Before 2020: likes / ratings / mean" line of P2's cards (interaction statistics)
    - the "(WineID n)" tag in the title (an identifier, not a description)

Offline:  card -> frozen text encoder -> L2-normalized embedding   (text_encode.py, needs torch)
Online:   mean of the liked wines' embeddings -> L2 -> cosine with each candidate
          (content.content_scores, exactly the kernel of the feature-based content model)

This module only needs numpy / pandas; the embeddings are read from files.
"""
import hashlib
import json
import re

import numpy as np

from p3data import ROOT, load_wines  # also sets sys.path for the P2 module

from wine_kg import load_normalized_wines, wine_card  # noqa: E402

TEXT_DIR = ROOT / "results" / "P3_L2" / "text"
VARIANTS = ("raw", "processed")
_ID_TAG = re.compile(r" \(WineID \d+\)$")


def processed_cards():
    """{WineID: card} from P2's template, without the statistics line and the id tag."""
    out = {}
    for r in load_normalized_wines().itertuples(index=False):
        lines = wine_card(r, stats_row=None).split("\n")
        lines[0] = _ID_TAG.sub("", lines[0])
        out[int(r.WineID)] = "\n".join(lines)
    return out


def raw_cards():
    """{WineID: card} with the same lines, filled with the unprocessed P1 values."""
    out = {}
    for r in load_wines().itertuples(index=False):
        out[int(r.WineID)] = "\n".join([
            f"# {r.WineName}",
            f"Type: {r.Type} · {r.Elaborate}",
            f"Grapes: {', '.join(r.Grapes)}",
            f"Origin: {r.RegionName}, {r.Country} · Winery: {r.WineryName}",
            f"Alcohol: {r.ABV:g}%",
            f"Pairs with: {', '.join(r.Harmonize)}"])
    return out


def build_cards(variant):
    if variant == "raw":
        return raw_cards()
    if variant == "processed":
        return processed_cards()
    raise ValueError(f"variant must be one of {VARIANTS}")


def cards_text(cards):
    """Canonical JSONL (sorted by WineID, LF) - the exact bytes that get hashed and encoded."""
    return "".join(json.dumps({"WineID": w, "card": cards[w]}, ensure_ascii=False) + "\n" for w in sorted(cards))


def cards_sha256(cards):
    return hashlib.sha256(cards_text(cards).encode("utf-8")).hexdigest()


def write_cards():
    """Write both card files; returns {variant: sha256}."""
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for v in VARIANTS:
        cards = build_cards(v)
        (TEXT_DIR / f"cards_{v}.jsonl").write_text(cards_text(cards), encoding="utf-8", newline="\n")
        out[v] = cards_sha256(cards)
    return out


def load_meta():
    return json.loads((TEXT_DIR / "encoding_meta.json").read_text(encoding="utf-8"))


def load_embeddings(variant, all_ids):
    """float64 [1007, d] rows aligned with all_ids; refuses embeddings of other card text."""
    meta = load_meta()["variants"][variant]
    if meta["cards_sha256"] != cards_sha256(build_cards(variant)):
        raise RuntimeError(f"{variant} embeddings were encoded from different card text; rerun text_encode.py")
    ids = np.load(TEXT_DIR / f"embedding_ids_{variant}.npy")
    if not np.array_equal(ids, all_ids):
        raise ValueError("embedding rows are not aligned with the sorted WineID index")
    X = np.load(TEXT_DIR / f"embeddings_{variant}.npy").astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":
    for v, h in write_cards().items():
        print(f"wrote results/P3_L2/text/cards_{v}.jsonl  sha256={h}")

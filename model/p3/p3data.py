"""P3 view of the P1 data: questions, candidate mask, index mappings.

Everything comes from the P1 loader (data/load_data.py). This module never
touches answers; evaluate.py is the only P3 module that does.

Index conventions
    all_ids   every wine (1,007), sorted by WineID  -> row of feature matrix / CF matrix
    items     the recommendable catalog (911), sorted by WineID -> column of score matrices
"""
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (HERE, ROOT / "data", ROOT / "EDA"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import guard  # noqa: E402

guard.install()

from load_data import load_catalog, load_history, load_questions, load_wines  # noqa: E402,F401

DATASET = ROOT / "data" / "dataset"
RESULTS = ROOT / "results" / "P3"
HIST_BUCKETS = {"history 3-4": (3, 4), "history 5-6": (5, 6),
                "history 7-9": (7, 9), "history 10+": (10, 10 ** 9)}


@dataclass
class Bundle:
    split: str
    all_ids: np.ndarray      # [1007] WineID
    items: np.ndarray        # [911] WineID (catalog)
    item_rows: np.ndarray    # [911] row of each catalog item in all_ids
    likes: np.ndarray        # [911] HistoryLikes
    is_tail: np.ndarray      # [911] bool, P1 PopGroup == "tail"
    qids: list
    user_ids: np.ndarray
    hist: list               # per question: liked WineIDs, oldest first
    hist_rows: list          # same, as rows of all_ids
    valid: np.ndarray        # [Q, 911] bool, True = candidate of that question
    hlen: np.ndarray
    half: np.ndarray         # "A" (odd question number, tuning) / "B" (even, reporting)

    @property
    def n(self):
        return len(self.qids)

    def candidates(self, i):
        return self.items[self.valid[i]]


def load_bundle(split="val", allow_test_questions=False):
    """Questions + candidate masks. Only "val" by default.

    allow_test_questions=True additionally permits split="test": it reads test QUESTIONS only (history and
    exclude list). It exists for the final ranking export, which needs Peter's explicit approval; the test
    ANSWERS stay blocked by guard.py in every case.
    """
    if split != "val" and not (split == "test" and allow_test_questions):
        raise PermissionError("This round is validation-only; the test split is locked until the next gate.")
    cat = load_catalog()
    items = cat["WineID"].to_numpy()
    all_ids = np.sort(load_wines()["WineID"].to_numpy())
    row = {w: i for i, w in enumerate(all_ids)}
    col = {w: j for j, w in enumerate(items)}
    qs = load_questions(split)
    valid = np.ones((len(qs), len(items)), dtype=bool)
    for i, q in enumerate(qs):
        valid[i, [col[w] for w in q["exclude"] if w in col]] = False
    qids = [q["question_id"] for q in qs]
    return Bundle(
        split=split, all_ids=all_ids, items=items,
        item_rows=np.array([row[w] for w in items]),
        likes=cat["HistoryLikes"].to_numpy(dtype=float),
        is_tail=(cat["PopGroup"] == "tail").to_numpy(),
        qids=qids, user_ids=np.array([q["user_id"] for q in qs]),
        hist=[q["history"] for q in qs],
        hist_rows=[np.array([row[w] for w in q["history"]]) for q in qs],
        valid=valid, hlen=np.array([len(q["history"]) for q in qs]),
        half=np.array(["A" if int(q[-5:]) % 2 == 1 else "B" for q in qids]),
    )


def sha256_lf(path):
    """SHA256 of a text file with CRLF folded to LF (matches the git blob / SHA256SUMS)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha256_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

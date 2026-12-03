"""PROVISIONAL validation evaluator (to be replaced by P4's shared evaluator).

This is the only P3 module that reads answers, and only validation answers.
Models hand over scores or rankings; nothing here feeds back into scoring.

Rank convention: score descending, ties by WineID ascending. One relevant
item per question, so
    HR@10   = 1[rank <= 10]
    NDCG@10 = 1 / log2(rank + 1) if rank <= 10 else 0
    MRR     = 1 / rank            (over the full candidate ranking)
"""
import numpy as np

import p3data
from p3data import HIST_BUCKETS

from load_data import load_answers as _p1_load_answers  # noqa: E402

K = 10


def load_val_answer_cols(bundle, half=None):
    """Column (catalog index) of each question's answer; -1 outside `half`.

    half="A" hides the Validation B answers from the caller (used while tuning).
    """
    if bundle.split != "val":
        raise PermissionError("Only validation answers may be read in this round.")
    ans = _p1_load_answers("val")
    col = {w: j for j, w in enumerate(bundle.items)}
    out = np.full(bundle.n, -1, dtype=int)
    for i, q in enumerate(bundle.qids):
        if half is None or bundle.half[i] == half:
            out[i] = col[ans[q]]
    return out


def ranks_from_scores(S, valid, ans_col, rows):
    """1-based rank of the answer for the selected questions (vectorized)."""
    idx = np.flatnonzero(rows)
    a_col = ans_col[idx]
    if (a_col < 0).any():
        raise ValueError("answers requested for questions that are hidden from this stage")
    Sm, v = S[idx], valid[idx]
    if not v[np.arange(len(idx)), a_col].all():
        raise ValueError("an answer is not among its question's candidates")
    a = Sm[np.arange(len(idx)), a_col][:, None]
    cols = np.arange(S.shape[1])[None, :]
    ahead = ((Sm > a) | ((Sm == a) & (cols < a_col[:, None]))) & v
    return 1 + ahead.sum(axis=1)


def ranks_from_rankings(rankings, answers):
    """rankings: {question_id: [WineID, ...]}, answers: {question_id: WineID}."""
    return {q: list(r).index(answers[q]) + 1 for q, r in rankings.items()}


def per_question(rank):
    rank = np.asarray(rank, dtype=float)
    hit = rank <= K
    return {"HR@10": hit.astype(float),
            "NDCG@10": np.where(hit, 1.0 / np.log2(rank + 1), 0.0),
            "MRR": 1.0 / rank}


def summarize(rank):
    return {k: float(v.mean()) for k, v in per_question(rank).items()}


def slice_masks(bundle, ans_col):
    """Boolean masks over questions. Head/tail follow P1's PopGroup of the answer."""
    known = ans_col >= 0
    tail = np.zeros(bundle.n, dtype=bool)
    tail[known] = bundle.is_tail[ans_col[known]]
    m = {"overall": known.copy(), "head items": known & ~tail, "tail items": known & tail}
    for name, (lo, hi) in HIST_BUCKETS.items():
        m[name] = known & (bundle.hlen >= lo) & (bundle.hlen <= hi)
    return m


def topk_stats(order, bundle, rows):
    """Catalog coverage and tail share of the top-10 lists (offline exposure proxies)."""
    top = order[rows][:, :K]
    return {"Coverage@10": float(len(np.unique(top)) / len(bundle.items)),
            "TailShare@10": float(bundle.is_tail[top].mean())}


def paired_bootstrap(x, y, n_boot=2000, seed=0):
    """Mean of x - y with a 95% percentile CI, resampling questions (paired)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "n": int(len(d)), "n_boot": n_boot, "seed": seed,
            "share_boot_above_0": float((boots > 0).mean())}

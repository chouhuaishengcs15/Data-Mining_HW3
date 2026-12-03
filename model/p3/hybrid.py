"""Components C-E - popularity, per-question min-max, weighted fusion, ranking.

    P(i)    = log(1 + HistoryLikes_i)                  (likes before 2020 only)
    norm(s) = (s - min) / (max - min) over the question's candidates; all 0 if flat
    s(u, i) = alpha * C_norm + beta * F_norm + gamma * P_norm,   weights >= 0, sum 1
    ranking = score descending, ties by WineID ascending (PROVISIONAL until P4 fixes a rule)

The same functions serve one question (1-D arrays over its candidates) and the
cached matrices ([questions, catalog] with a `valid` mask), so both give
bit-identical numbers.
"""
import numpy as np

EPS = 1e-12
GRID_STEPS = 10


def log_popularity(likes):
    return np.log1p(np.asarray(likes, dtype=np.float64))


def minmax(s):
    """1-D min-max over one question's candidates."""
    lo, hi = s.min(), s.max()
    span = hi - lo
    return (s - lo) / span if span > EPS else np.zeros_like(s)


def minmax_rows(S, valid):
    """Row-wise min-max using only valid candidates; invalid cells become 0."""
    lo = np.where(valid, S, np.inf).min(axis=1, keepdims=True)
    hi = np.where(valid, S, -np.inf).max(axis=1, keepdims=True)
    span = hi - lo
    flat = ~(span > EPS)
    out = (S - lo) / np.where(flat, 1.0, span)
    out[np.broadcast_to(flat, out.shape)] = 0.0
    return np.where(valid, out, 0.0)


def weight_grid(steps=GRID_STEPS):
    """All integer triples (a, b, c) >= 0 with a + b + c = steps (66 for steps=10)."""
    return [(a, b, steps - a - b) for a in range(steps + 1) for b in range(steps + 1 - a)]


def fuse(cn, fn, pn, w):
    """w = (a, b, c) non-negative; the weights actually applied are w / sum(w)."""
    a, b, c = w
    total = a + b + c
    if total <= 0:
        raise ValueError("fusion weights must not all be zero")
    return (a * cn + b * fn + c * pn) / total


def rank_order(scores, wine_ids):
    """Positions sorted by score descending, then WineID ascending."""
    return np.lexsort((wine_ids, -scores))


def order_matrix(S, valid):
    """Per row: catalog columns sorted by score desc / WineID asc, valid ones first.

    Catalog columns are sorted by WineID, so a stable sort keeps the tie rule.
    Returns (order [Q, n_items], n_valid [Q]); only order[i, :n_valid[i]] is the ranking.
    """
    order = np.argsort(-np.where(valid, S, -np.inf), axis=1, kind="stable")
    return order, valid.sum(axis=1)

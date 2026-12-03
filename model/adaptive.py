"""Interaction-aware adaptive hybrid (two branches, no popularity score).

    g(i)    = HistoryLikes_i / (HistoryLikes_i + tau)          tau > 0, likes before 2020 only
    s(u, i) = g(i) * F_norm(u, i) + (1 - g(i)) * C_norm(u, i)

F_norm is the collaborative branch (item-CF or EASE), C_norm the knowledge branch (P2 feature
content or KG-PPR), each min-max normalized over the question's candidates as in Gate 1.

g depends only on the CANDIDATE wine's own history like count. It is a proxy for how much
collaborative evidence the wine has, not a calibrated confidence. It never looks at the answer,
at the answer's head/tail group, or at the user.

The fixed two-branch reference uses one weight for every wine:
    s(u, i) = w * F_norm(u, i) + (1 - w) * C_norm(u, i)
"""
import numpy as np

import hybrid

TAUS = [1, 3, 10, 30, 100, 300]
FIXED_STEPS = 10                      # CF weight w in {0.0, 0.1, ..., 1.0}


def gate(likes, tau):
    """g in [0, 1): 0 for a wine nobody liked, -> 1 as likes grow; increasing in likes, decreasing in tau."""
    if not tau > 0:
        raise ValueError("tau must be positive")
    likes = np.asarray(likes, dtype=np.float64)
    if (likes < 0).any():
        raise ValueError("like counts must be non-negative")
    return likes / (likes + tau)


def adaptive_fuse(fn, cn, g):
    """fn, cn: normalized branch scores ([Q, n_items] or 1-D over candidates); g: gate of each column / candidate."""
    return g * fn + (1.0 - g) * cn


def fixed_fuse(fn, cn, w):
    """w = integer CF weight in 0..FIXED_STEPS (w / FIXED_STEPS is applied)."""
    if not 0 <= w <= FIXED_STEPS:
        raise ValueError("w must be in 0..%d" % FIXED_STEPS)
    return (w * fn + (FIXED_STEPS - w) * cn) / FIXED_STEPS


def recommend(f_raw, c_raw, likes, tau, wine_ids):
    """One question: raw branch scores over its candidates -> (ranked WineIDs, fused scores)."""
    wine_ids = np.asarray(wine_ids)
    s = adaptive_fuse(hybrid.minmax(f_raw), hybrid.minmax(c_raw), gate(likes, tau))
    order = hybrid.rank_order(s, wine_ids)
    return wine_ids[order], s[order]

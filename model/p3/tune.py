"""Fusion-weight search on cached, normalized branch scores (Validation A only).

    66 integer triples (a, b, c), a + b + c = 10  ->  alpha, beta, gamma = a/10, b/10, c/10
    primary NDCG@10, then HR@10, then MRR, then the smallest (a, b, c)  (fixed, deterministic)

The caller passes answer columns that are -1 outside half A, so this code
cannot score a Validation B question even by mistake.
"""
import pandas as pd

import evaluate
import hybrid

SELECTION_RULE = ("maximize NDCG@10 on Validation A; ties -> higher HR@10 -> higher MRR -> "
                  "lexicographically smallest integer weights (a, b, c)")


def grid_search(cn, fn, pn, valid, ans_col, rows, steps=hybrid.GRID_STEPS):
    out = []
    for w in hybrid.weight_grid(steps):
        r = evaluate.ranks_from_scores(hybrid.fuse(cn, fn, pn, w), valid, ans_col, rows)
        out.append({"a": w[0], "b": w[1], "c": w[2], "alpha": w[0] / steps, "beta": w[1] / steps,
                    "gamma": w[2] / steps, "n": int(rows.sum()), **evaluate.summarize(r)})
    return pd.DataFrame(out)


def select(grid, min_a=0):
    """Best row of a grid_search table under SELECTION_RULE, with a >= min_a."""
    g = grid[grid["a"] >= min_a].copy()
    for m in ("NDCG@10", "HR@10", "MRR"):
        g[m + "_r"] = g[m].round(12)
    g = g.sort_values(["NDCG@10_r", "HR@10_r", "MRR_r", "a", "b", "c"],
                      ascending=[False, False, False, True, True, True], kind="stable")
    best = g.iloc[0]
    return {"int": [int(best["a"]), int(best["b"]), int(best["c"])],
            "alpha": float(best["alpha"]), "beta": float(best["beta"]), "gamma": float(best["gamma"]),
            "A_metrics": {m: float(best[m]) for m in ("HR@10", "NDCG@10", "MRR")}}

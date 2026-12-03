"""P3-V0: reproduce P2's Content-based + Popularity check under P2's ORIGINAL rules.

    score(u, i) = cos(profile_u, x_i) + (b + 1e-6) * pop_i,   pop_i = log1p(likes_i) / max
    rank        = number of candidates with score >= the answer's score  (pessimistic)
    A = odd question ids (tune b and field weights), B = even ids (report)

This is an independent re-implementation on top of the P3 data bundle (float32
like the original). It is compared with
    (1) P2's committed table        results/EDA/table_feature_check_val.csv
    (2) a rerun of P2's own script  results/P3/reproduction/p2_script_rerun_table.csv
        (EDA/validate_features.py executed unchanged in an isolated copy of HEAD)
Nothing here is used to pick P3's model; the common evaluator is in evaluate.py.

Usage (repo root):  python model/p3/reproduce_p2.py
"""
import json
import time

import numpy as np
import pandas as pd

import evaluate
from p3data import RESULTS, ROOT, load_bundle

from wine_kg import DEFAULT_WEIGHTS, item_features  # noqa: E402

K = 10
GRID = [0.0, 0.5, 1.0, 2.0, 4.0]
BETAS = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
OUT = RESULTS / "reproduction"


def p2_pop(bundle):
    lp = np.log1p(bundle.likes)
    return lp / lp.max()


def p2_scores(X, bundle, beta):
    """X: P2 feature matrix (float32, rows aligned with bundle.all_ids)."""
    Xc = X[bundle.item_rows]
    P = np.zeros((bundle.n, X.shape[1]), dtype=np.float32)
    for i, h in enumerate(bundle.hist_rows):
        P[i] = X[h].mean(axis=0)
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    return P @ Xc.T + (beta + 1e-6) * p2_pop(bundle)[None, :]


def p2_ranks(S, bundle, ans_col):
    S = np.where(bundle.valid, S, -np.inf)
    a = S[np.arange(len(S)), ans_col]
    return (S >= a[:, None]).sum(axis=1)


def p2_metrics(r):
    hit = r <= K
    return {"HR@10": float(hit.mean()),
            "NDCG@10": float(np.where(hit, 1 / np.log2(r + 1), 0).mean()),
            "MRR": float((1 / r).mean())}


def tune_beta(bundle, ans_col, X, sel):
    return max(BETAS, key=lambda b: p2_metrics(p2_ranks(p2_scores(X, bundle, b), bundle, ans_col)[sel])["NDCG@10"])


def tune_weights(bundle, ans_col, sel, beta):
    w = dict(DEFAULT_WEIGHTS)

    def score(wts):
        X, _, _ = item_features("processed", weights=wts)
        return p2_metrics(p2_ranks(p2_scores(X, bundle, beta), bundle, ans_col)[sel])["NDCG@10"]

    best = score(w)
    for _ in range(2):
        for f in list(DEFAULT_WEIGHTS):
            for g in GRID:
                if g == w[f]:
                    continue
                trial = {**w, f: g}
                s = score(trial)
                if s > best + 1e-5:
                    best, w = s, trial
    return w


def main():
    t0 = time.perf_counter()
    b = load_bundle("val")
    ans = evaluate.load_val_answer_cols(b)
    A, B = b.half == "A", b.half == "B"
    tail = b.is_tail[ans]
    slices = {"all": B, "answer=tail": B & tail, "answer=head": B & ~tail,
              "history 3-4": B & (b.hlen <= 4), "history 10+": B & (b.hlen >= 10)}

    Xr, ids, _ = item_features("raw")
    Xp, _, _ = item_features("processed")
    assert np.array_equal(ids, b.all_ids)
    beta0 = tune_beta(b, ans, Xp, A)
    tuned_w = tune_weights(b, ans, A, beta0)
    Xt, _, _ = item_features("processed", weights=tuned_w)

    runs = {"MostPop": p2_ranks(np.broadcast_to(p2_pop(b), b.valid.shape).copy(), b, ans)}
    variants = {"raw": Xr, "processed (default weights)": Xp, "processed (weights tuned on A)": Xt}
    betas, ties = {}, {}
    for name, X in variants.items():
        S0 = p2_scores(X, b, 0.0)
        runs[f"content: {name}"] = p2_ranks(S0, b, ans)
        betas[name] = tune_beta(b, ans, X, A)
        runs[f"content+pop: {name}"] = p2_ranks(p2_scores(X, b, betas[name]), b, ans)
        # how fragile is the pessimistic rank? candidates within 1e-5 of the answer's score
        Sm = np.where(b.valid, S0, -np.inf)
        a = Sm[np.arange(b.n), ans][:, None]
        near = (np.abs(Sm - a) <= 1e-5).sum(axis=1) - 1
        ties[name] = {"B_questions_with_near_tie_at_answer": int((near[B] > 0).sum()),
                      "B_mean_near_tied_candidates": float(near[B].mean())}

    mine = pd.DataFrame([{"method": m, "slice": s, "n": int(sel.sum()), **p2_metrics(r[sel])}
                         for m, r in runs.items() for s, sel in slices.items()])
    orig = pd.read_csv(ROOT / "results" / "EDA" / "table_feature_check_val.csv")
    rerun = pd.read_csv(OUT / "p2_script_rerun_table.csv")
    key = ["method", "slice"]
    long = lambda df, name: df.melt(id_vars=key + ["n"], var_name="metric", value_name=name)  # noqa: E731
    t = long(orig, "p2_original").merge(long(rerun, "p2_script_rerun"), on=key + ["n", "metric"]) \
        .merge(long(mine, "p3_reimplementation"), on=key + ["n", "metric"])
    t["p3_reimplementation_4dp"] = t["p3_reimplementation"].round(4)
    t["absdiff_rerun_vs_original"] = (t["p2_script_rerun"] - t["p2_original"]).abs().round(4)
    t["absdiff_p3_vs_original"] = (t["p3_reimplementation_4dp"] - t["p2_original"]).abs().round(4)
    t["absdiff_p3_vs_rerun"] = (t["p3_reimplementation_4dp"] - t["p2_script_rerun"]).abs().round(4)
    order = {m: i for i, m in enumerate(orig["method"].drop_duplicates())}
    t = t.sort_values(by=["method", "slice", "metric"], key=lambda s: s.map(order) if s.name == "method" else s,
                      kind="stable").reset_index(drop=True)
    t.to_csv(RESULTS / "reproduction_results.csv", index=False, lineterminator="\n", float_format="%.6f")

    p2_json = json.loads((ROOT / "results" / "EDA" / "feature_check_val.json").read_text(encoding="utf-8"))
    summary = {
        "protocol": "P2 original rules: +1e-6*pop tie term, pessimistic rank, tuned on A (odd ids), reported on B (even ids)",
        "tuned_field_weights": {"p2_original": p2_json["tuned_field_weights"], "p3_reimplementation": tuned_w,
                                "match": p2_json["tuned_field_weights"] == tuned_w},
        "beta_tuned_on_A": {"p2_original": p2_json["beta_tuned_on_A"], "p3_reimplementation": betas,
                            "match": p2_json["beta_tuned_on_A"] == betas},
        "cells_compared": int(len(t)),
        "cells_differing_rerun_vs_original": int((t["absdiff_rerun_vs_original"] > 0).sum()),
        "cells_differing_p3_vs_original": int((t["absdiff_p3_vs_original"] > 0).sum()),
        "cells_differing_p3_vs_rerun": int((t["absdiff_p3_vs_rerun"] > 0).sum()),
        "max_absdiff_p3_vs_original": float(t["absdiff_p3_vs_original"].max()),
        "max_absdiff_rerun_vs_original": float(t["absdiff_rerun_vs_original"].max()),
        "near_ties_content_only": ties,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT / "reproduction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    show = t[(t["slice"] == "all") & (t["metric"] != "MRR")]
    pd.set_option("display.width", 220)
    print(show[["method", "metric", "p2_original", "p2_script_rerun", "p3_reimplementation_4dp",
                "absdiff_p3_vs_original"]].to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"}, indent=2))
    bad = t[(t["absdiff_p3_vs_original"] > 0) | (t["absdiff_rerun_vs_original"] > 0)]
    if len(bad):
        print("\ncells that differ from P2's committed table:\n", bad.to_string(index=False))


if __name__ == "__main__":
    main()

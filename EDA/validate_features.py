"""Does the P2 processing carry signal? A VALIDATION-ONLY sanity check.

This is not the official experiment (that is P3's model + P4's evaluation).
It keeps one very simple model fixed and changes only the data processing:

    score(u, i) = cos(profile_u, x_i) + beta * pop_i
    profile_u   = mean feature vector of the wines u liked before 2020
    pop_i       = log(1 + history likes of i) / max      (history period only)

and compares feature variants built by wine_kg.item_features():
    raw        one-hot of the raw columns (no processing)
    processed  normalized + hierarchy + IDF + field balancing (ours)

Protocol (test set is never opened):
    validation questions are split by question number into half A (odd) and
    half B (even). Field weights and beta are chosen on A; every number in the
    report is measured on B, so the choice is not scored on the data it was
    tuned on. Metrics: HR@10, NDCG@10, MRR over the full candidate list.

Usage (repo root):  python EDA/validate_features.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wine_kg import DEFAULT_WEIGHTS, ROOT, item_features, load_catalog  # noqa: E402

sys.path.insert(0, str(ROOT / "data"))
from load_data import load_answers, load_questions  # noqa: E402

OUT = ROOT / "results" / "EDA"
K = 10
FIELDS = list(DEFAULT_WEIGHTS)
GRID = [0.0, 0.5, 1.0, 2.0, 4.0]
BETAS = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]


class Bench:
    def __init__(self, split="val"):
        cat = load_catalog()
        self.items = cat["WineID"].to_numpy()
        col = {w: j for j, w in enumerate(self.items)}
        likes = cat["HistoryLikes"].to_numpy(dtype=float)
        self.pop = np.log1p(likes) / np.log1p(likes).max()
        self.tail = dict(zip(cat["WineID"], cat["PopGroup"] == "tail"))
        qs = load_questions(split)
        ans = load_answers(split)
        n = len(qs)
        self.mask = np.zeros((n, len(self.items)), dtype=bool)  # True = excluded
        self.ans_col = np.empty(n, dtype=int)
        self.hist = [q["history"] for q in qs]
        self.qid = [q["question_id"] for q in qs]
        for i, q in enumerate(qs):
            ex = [col[w] for w in q["exclude"] if w in col]
            self.mask[i, ex] = True
            self.ans_col[i] = col[ans[q["question_id"]]]
        self.half = np.array([int(q[-5:]) % 2 for q in self.qid])  # 1 = A (tune), 0 = B (report)
        self.ans_tail = np.array([self.tail[self.items[c]] for c in self.ans_col])
        self.hlen = np.array([len(h) for h in self.hist])

    def scores(self, X, ids, beta):
        pos = {w: i for i, w in enumerate(ids)}
        Xc = X[[pos[w] for w in self.items]]
        P = np.zeros((len(self.hist), X.shape[1]), dtype=np.float32)
        for i, h in enumerate(self.hist):
            P[i] = X[[pos[w] for w in h]].mean(axis=0)
        P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
        # 1e-6 * pop only breaks exact ties (e.g. identical attribute vectors)
        return P @ Xc.T + (beta + 1e-6) * self.pop[None, :]

    def ranks(self, S):
        S = np.where(self.mask, -np.inf, S)
        a = S[np.arange(len(S)), self.ans_col]
        # pessimistic: a candidate with an equal score is ranked above the answer
        return 1 + (S >= a[:, None]).sum(axis=1) - 1

    @staticmethod
    def metrics(r):
        hit = r <= K
        return {"HR@10": float(hit.mean()),
                "NDCG@10": float(np.where(hit, 1 / np.log2(r + 1), 0).mean()),
                "MRR": float((1 / r).mean())}


def bootstrap_diff(ra, rb, n=1000, seed=0):
    """95% CI of NDCG@10(a) - NDCG@10(b), resampling questions."""
    rng = np.random.default_rng(seed)
    na = np.where(ra <= K, 1 / np.log2(ra + 1), 0)
    nb = np.where(rb <= K, 1 / np.log2(rb + 1), 0)
    d = na - nb
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    return [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def tune_weights(bench, sel, beta):
    """Coordinate search over field weights on half A (NDCG@10, fixed beta)."""
    w = dict(DEFAULT_WEIGHTS)

    def score(wts):
        X, ids, _ = item_features("processed", weights=wts)
        r = bench.ranks(bench.scores(X, ids, beta))
        return Bench.metrics(r[sel])["NDCG@10"]

    best = score(w)
    for _ in range(2):  # two passes are enough to converge here
        for f in FIELDS:
            for g in GRID:
                if g == w[f]:
                    continue
                trial = {**w, f: g}
                s = score(trial)
                if s > best + 1e-5:
                    best, w = s, trial
    return w, best


def tune_beta(bench, X, ids, sel):
    best = max(BETAS, key=lambda b: Bench.metrics(bench.ranks(bench.scores(X, ids, b))[sel])["NDCG@10"])
    return best


def main():
    t0 = time.perf_counter()
    b = Bench("val")
    A, B = b.half == 1, b.half == 0
    slices = {"all": B, "answer=tail": B & b.ans_tail, "answer=head": B & ~b.ans_tail,
              "history 3-4": B & (b.hlen <= 4), "history 10+": B & (b.hlen >= 10)}

    Xr, idr, _ = item_features("raw")
    Xp, idp, _ = item_features("processed")
    beta0 = tune_beta(b, Xp, idp, A)        # beta for default weights, on A
    tuned_w, _ = tune_weights(b, A, beta0)  # then field weights under that beta, on A
    Xt, idt, _ = item_features("processed", weights=tuned_w)

    runs = {"MostPop": b.ranks(np.broadcast_to(b.pop, b.mask.shape).copy())}
    variants = {"raw": (Xr, idr), "processed (default weights)": (Xp, idp),
                "processed (weights tuned on A)": (Xt, idt)}
    betas = {}
    for name, (X, ids) in variants.items():
        runs[f"content: {name}"] = b.ranks(b.scores(X, ids, 0.0))
        betas[name] = tune_beta(b, X, ids, A)
        runs[f"content+pop: {name}"] = b.ranks(b.scores(X, ids, betas[name]))

    rows = []
    for name, r in runs.items():
        for s, sel in slices.items():
            rows.append({"method": name, "slice": s, "n": int(sel.sum()), **Bench.metrics(r[sel])})
    table = pd.DataFrame(rows)
    table.to_csv(lineterminator="\n", path_or_buf=OUT / "table_feature_check_val.csv", index=False, float_format="%.4f")

    # ablation on half B: drop one field at a time from the tuned weights (content+pop)
    abl = []
    bt = betas["processed (weights tuned on A)"]
    base = Bench.metrics(runs["content+pop: processed (weights tuned on A)"][B])["NDCG@10"]
    for f in FIELDS:
        if tuned_w[f] == 0:
            continue
        X, ids, _ = item_features("processed", weights={**tuned_w, f: 0.0})
        m = Bench.metrics(b.ranks(b.scores(X, ids, bt))[B])
        abl.append({"removed_field": f, "NDCG@10": m["NDCG@10"], "delta": m["NDCG@10"] - base})
    abl = pd.DataFrame(abl).sort_values("delta")
    abl.to_csv(lineterminator="\n", path_or_buf=OUT / "table_feature_ablation_val.csv", index=False, float_format="%.4f")

    ci = {
        "processed(tuned) - raw, content only": bootstrap_diff(
            runs["content: processed (weights tuned on A)"][B], runs["content: raw"][B]),
        "processed(default) - raw, content only": bootstrap_diff(
            runs["content: processed (default weights)"][B], runs["content: raw"][B]),
        "processed(tuned)+pop - raw+pop": bootstrap_diff(
            runs["content+pop: processed (weights tuned on A)"][B], runs["content+pop: raw"][B]),
        "processed(tuned)+pop - MostPop": bootstrap_diff(
            runs["content+pop: processed (weights tuned on A)"][B], runs["MostPop"][B]),
    }
    summary = {"protocol": "validation only; tuned on odd question ids (A), reported on even (B)",
               "n_tune_A": int(A.sum()), "n_report_B": int(B.sum()),
               "tuned_field_weights": tuned_w, "beta_tuned_on_A": betas,
               "ndcg10_diff_bootstrap_95ci": ci, "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (OUT / "feature_check_val.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    pd.set_option("display.width", 200)
    piv = table.pivot_table(index="method", columns="slice", values="NDCG@10", sort=False)
    print(table[table["slice"] == "all"].to_string(index=False, float_format="%.4f"))
    print("\nNDCG@10 by slice (half B)\n", piv.round(4).to_string())
    print("\nablation (half B)\n", abl.to_string(index=False, float_format="%.4f"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

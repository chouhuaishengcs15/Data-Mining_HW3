"""Recommendation pipeline (no answers anywhere in this file).

Offline (once):  feature matrix X (P2), item-item similarity S (history), log popularity.
Per request:     history + candidates -> C, F, P -> min-max -> weighted fusion -> full ranking.

    rec = HybridRecommender.build("processed", weights=(a, b, c))
    ranked_ids, scores = rec.recommend(q["history"], q["candidates"])

Usage (repo root), writes full validation rankings for the frozen M0 / M1 config:
    python model/p3/predict.py
"""
import gzip
import json
import time

import numpy as np

import collaborative
import content
import hybrid
import p3data
from p3data import DATASET, RESULTS, load_bundle, load_catalog, load_history, sha256_lf

SIM_CACHE = RESULTS / "cache" / "item_similarity.npz"


def get_similarity(all_ids, timings=None, use_cache=True):
    """Item-item similarity from history.csv; cached with a key of its inputs."""
    key = collaborative.cache_key(sha256_lf(DATASET / "history.csv"), all_ids)
    t = time.perf_counter()
    R, _ = collaborative.build_interactions(load_history(), all_ids)
    S = collaborative.item_similarity(R)
    if timings is not None:
        timings["cf_matrix_build_seconds"] = time.perf_counter() - t
        timings["cf_interactions"] = {"users": int(R.shape[0]), "items": int(R.shape[1]), "likes": int(R.nnz)}
    if use_cache:
        cached = collaborative.load_similarity(SIM_CACHE, key)
        if cached is None:
            collaborative.save_similarity(SIM_CACHE, S, all_ids, key)
        elif not np.array_equal(cached, S):
            raise RuntimeError("stale item-similarity cache: key matches but values differ")
    return S, key


class HybridRecommender:
    def __init__(self, X, S, all_ids, logpop_all, weights):
        self.X, self.S, self.all_ids = X, S, np.asarray(all_ids)
        self.logpop_all, self.weights = logpop_all, tuple(weights)
        self.row = {w: i for i, w in enumerate(self.all_ids)}

    @classmethod
    def build(cls, variant, weights, S=None):
        cat = load_catalog()
        all_ids = np.sort(p3data.load_wines()["WineID"].to_numpy())
        X, _ = content.load_features(variant, all_ids)
        if S is None:
            S, _ = get_similarity(all_ids)
        logpop = np.zeros(len(all_ids))  # wines outside the catalog are never candidates
        pos = {w: i for i, w in enumerate(all_ids)}
        logpop[[pos[w] for w in cat["WineID"]]] = hybrid.log_popularity(cat["HistoryLikes"])
        return cls(X, S, all_ids, logpop, weights)

    def components(self, history, candidates):
        """Raw branch scores for one question: dict of 1-D arrays aligned with `candidates`."""
        h = np.array([self.row[w] for w in history])
        c = np.array([self.row[w] for w in candidates])
        return {"C": content.content_scores(self.X, h, c),
                "F": collaborative.cf_scores(self.S, h, c),
                "P": self.logpop_all[c]}

    def recommend(self, history, candidates):
        """(ranked WineIDs, their fused scores) for the full candidate list."""
        cand = np.asarray(candidates)
        comp = self.components(history, cand)
        s = hybrid.fuse(hybrid.minmax(comp["C"]), hybrid.minmax(comp["F"]),
                        hybrid.minmax(comp["P"]), self.weights)
        order = hybrid.rank_order(s, cand)
        return cand[order], s[order]


def score_matrices(bundle, feats, S, timings=None):
    """Cache raw branch scores as [questions, catalog] matrices (0 where not a candidate).

    feats: {variant: X}. Returns {"C_<variant>": ..., "F": ..., "P": ...}.
    Built question by question with the same kernels HybridRecommender uses.
    """
    Q, n = bundle.n, len(bundle.items)
    out = {f"C_{v}": np.zeros((Q, n)) for v in feats}
    out["F"] = np.zeros((Q, n))
    spent = {k: 0.0 for k in out}
    for i in range(Q):
        v, h = bundle.valid[i], bundle.hist_rows[i]
        c = bundle.item_rows[v]
        for name, X in feats.items():
            t = time.perf_counter()
            out[f"C_{name}"][i, v] = content.content_scores(X, h, c)
            spent[f"C_{name}"] += time.perf_counter() - t
        t = time.perf_counter()
        out["F"][i, v] = collaborative.cf_scores(S, h, c)
        spent["F"] += time.perf_counter() - t
    out["P"] = np.where(bundle.valid, hybrid.log_popularity(bundle.likes)[None, :], 0.0)
    if timings is not None:
        timings["score_matrix_seconds"] = spent
    return out


def write_rankings(path, bundle, order, n_valid, model):
    """Full ranking per question as deterministic gzip JSONL (mtime=0)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        for i, q in enumerate(bundle.qids):
            rec = {"question_id": q, "user_id": int(bundle.user_ids[i]), "model": model,
                   "ranked_wine_ids": bundle.items[order[i, :n_valid[i]]].tolist()}
            gz.write((json.dumps(rec, separators=(",", ":")) + "\n").encode())


def main():
    cfg = json.loads((RESULTS / "candidate_config.json").read_text(encoding="utf-8"))
    w = tuple(cfg["strict_common_weights"]["int"])
    bundle = load_bundle("val")
    S, _ = get_similarity(bundle.all_ids)
    for model, variant in (("M0_Hybrid_Raw", "raw"), ("M1_Hybrid_Processed", "processed")):
        rec = HybridRecommender.build(variant, w, S=S)
        path = RESULTS / "rankings" / f"validation_rankings_{model}.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for i, q in enumerate(bundle.qids):
                ranked, _ = rec.recommend(bundle.hist[i], bundle.candidates(i))
                line = {"question_id": q, "user_id": int(bundle.user_ids[i]), "model": model,
                        "ranked_wine_ids": ranked.tolist()}
                gz.write((json.dumps(line, separators=(",", ":")) + "\n").encode())
        print("wrote", path.relative_to(p3data.ROOT))


if __name__ == "__main__":
    main()

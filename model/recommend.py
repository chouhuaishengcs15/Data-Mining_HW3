"""One recommendation API for every final candidate model of P3 (no answers anywhere in this file).

    import recommend
    rec = recommend.build("ItemCF")                       # see CANDIDATES for the names
    ranked_ids, scores = rec.recommend(history, candidates)

    history     the user's liked WineIDs before the split date (q["history"] of a P1 question)
    candidates  WineIDs to rank = catalog minus q["exclude"]  (see candidate_ids)
    returns     every candidate exactly once, best first: score descending, ties by WineID ascending
                (PROVISIONAL tie rule until P4 fixes the shared one), and the matching scores

All settings come from the frozen config files of the gates; nothing is tuned here.
The offline structures (features, item-item matrices) are built once per process and shared.

Command line demo (validation questions only; prints the recommendation, never the answer):
    python model/recommend.py --model ItemCF --question val_00012 --top 10
    python model/recommend.py --list
"""
import argparse
import json

import numpy as np

import collaborative
import content
import ease
import fease
import hybrid
import p3data
from p3data import ROOT, load_catalog, load_history

RESULTS = ROOT / "results"
# name -> (kind, variant, gate model name used in the result tables, where the setting was frozen)
CANDIDATES = {
    "MostPop": ("pop", None, "B0_MostPop", "none (no hyperparameter)"),
    "ItemCF": ("itemcf", None, "B1_ItemCF", "none (no hyperparameter)"),
    "Content_Raw": ("content", "raw", "Content_Raw", "none (P2 raw features)"),
    "Content_Processed": ("content", "processed", "Content_Processed", "none (P2 processed features, default field weights)"),
    "FixedHybrid_Raw": ("hybrid", "raw", "M0_Hybrid_Raw", "results/P3/candidate_config.json"),
    "FixedHybrid_Processed": ("hybrid", "processed", "M1_Hybrid_Processed", "results/P3/candidate_config.json"),
    "EASE": ("ease", None, "EASE", "results/P3_L2/candidate_config.json"),
    "FE_EASE_Raw": ("fease_primary", "raw", "FE_EASE_Raw", "results/P3_L2D/candidate_config.json (primary rule)"),
    "FE_EASE_Processed": ("fease_primary", "processed", "FE_EASE_Processed", "results/P3_L2D/candidate_config.json (primary rule)"),
    "FE_EASEmax_Raw": ("fease_secondary", "raw", "FE_EASEmax_Raw", "results/P3_L2D/candidate_config.json (secondary rule)"),
    "FE_EASEmax_Processed": ("fease_secondary", "processed", "FE_EASEmax_Processed", "results/P3_L2D/candidate_config.json (secondary rule)"),
}
_shared = {}


def _cfg(folder):
    return json.loads((RESULTS / folder / "candidate_config.json").read_text(encoding="utf-8"))


def shared():
    """Offline structures built once from history.csv, catalog.csv and P2's feature files."""
    if not _shared:
        all_ids = np.sort(p3data.load_wines()["WineID"].to_numpy())
        cat = load_catalog()
        row = {int(w): i for i, w in enumerate(all_ids)}
        R, _ = collaborative.build_interactions(load_history(), all_ids)
        logpop = np.zeros(len(all_ids))                 # wines outside the catalog are never candidates
        logpop[[row[int(w)] for w in cat["WineID"]]] = hybrid.log_popularity(cat["HistoryLikes"])
        _shared.update(all_ids=all_ids, row=row, R=R, logpop=logpop, catalog_ids=cat["WineID"].to_numpy(),
                       feats={}, S=None, G=None, B={}, K={})
    return _shared


def _features(v):
    s = shared()
    if v not in s["feats"]:
        s["feats"][v], _ = content.load_features(v, s["all_ids"])
    return s["feats"][v]


def _item_cf():
    s = shared()
    if s["S"] is None:
        s["S"] = collaborative.item_similarity(s["R"])
    return s["S"]


def _ease_matrix(variant, rho):
    s = shared()
    key = (variant if rho else None, float(rho))
    if key not in s["B"]:
        if s["G"] is None:
            s["G"] = ease.gram(s["R"])
        if rho:
            if variant not in s["K"]:
                s["K"][variant] = fease.feature_gram(_features(variant))
            s["B"][key] = fease.fit(s["G"], s["K"][variant], rho, fease.LAMBDA)
        else:
            s["B"][key] = ease.fit(s["G"], _cfg("P3_L2")["ease"]["lambda"])
    return s["B"][key]


class Recommender:
    def __init__(self, name, setting, score_fn):
        self.name, self.setting, self._score = name, setting, score_fn
        self._row = shared()["row"]

    def scores(self, history, candidates):
        """Unsorted scores aligned with `candidates`."""
        h = np.array([self._row[int(w)] for w in history])
        c = np.array([self._row[int(w)] for w in candidates])
        return self._score(h, c)

    def recommend(self, history, candidates):
        cand = np.asarray(candidates)
        s = self.scores(history, cand)
        if not np.isfinite(s).all():
            raise FloatingPointError(f"{self.name}: non-finite score")
        order = hybrid.rank_order(s, cand)
        return cand[order], s[order]


def build(name):
    if name not in CANDIDATES:
        raise KeyError(f"unknown model '{name}'; choose one of {list(CANDIDATES)}")
    kind, v, _, _ = CANDIDATES[name]
    s = shared()
    if kind == "pop":
        return Recommender(name, "log(1 + HistoryLikes)", lambda h, c: s["logpop"][c])
    if kind == "itemcf":
        S = _item_cf()
        return Recommender(name, "item-item cosine on binary likes, mean over the liked wines", lambda h, c: collaborative.cf_scores(S, h, c))
    if kind == "content":
        X = _features(v)
        return Recommender(name, f"cosine(user profile, wine), P2 {v} features", lambda h, c: content.content_scores(X, h, c))
    if kind == "hybrid":
        w = tuple(_cfg("P3")["strict_common_weights"]["int"])
        X, S = _features(v), _item_cf()
        return Recommender(name, "alpha/beta/gamma = " + "/".join(f"{x / 10:.1f}" for x in w) + f", P2 {v} features, per-question min-max",
                           lambda h, c: hybrid.fuse(hybrid.minmax(content.content_scores(X, h, c)), hybrid.minmax(collaborative.cf_scores(S, h, c)),
                                                    hybrid.minmax(s["logpop"][c]), w))
    if kind == "ease":
        B = _ease_matrix(None, 0.0)
        return Recommender(name, f"lambda = {_cfg('P3_L2')['ease']['lambda']}", lambda h, c: ease.ease_scores(B, h, c))
    rule = "primary_common" if kind == "fease_primary" else "secondary_common"
    c_ = _cfg("P3_L2D")[rule]
    if c_ is None:
        raise ValueError(f"{name}: no setting was selected under the {rule} rule")
    B = _ease_matrix(v, c_["rho"])
    return Recommender(name, f"rho = {c_['rho']:g}, lambda = {fease.LAMBDA}, P2 {v} features", lambda h, c: ease.ease_scores(B, h, c))


def candidate_ids(question):
    """Catalog wines (911) minus the question's exclude list, sorted by WineID. `exclude` is used for nothing else."""
    ex = set(question["exclude"])
    return np.array([int(w) for w in shared()["catalog_ids"] if int(w) not in ex])


def main():
    ap = argparse.ArgumentParser(description="Recommend for one validation question (no answers are read).")
    ap.add_argument("--model", default="ItemCF", help="one of: " + ", ".join(CANDIDATES))
    ap.add_argument("--question", default="val_00001", help="question_id of a validation question")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--list", action="store_true", help="list the model names and exit")
    args = ap.parse_args()
    if args.list:
        for name, (_, _, gate_name, frozen) in CANDIDATES.items():
            print(f"{name:24s} result-table name: {gate_name:26s} setting from: {frozen}")
        return
    from p3data import load_questions
    q = next((x for x in load_questions("val") if x["question_id"] == args.question), None)
    if q is None:
        raise SystemExit(f"no validation question with id {args.question}")
    rec = build(args.model)
    cand = candidate_ids(q)
    ranked, scores = rec.recommend(q["history"], cand)
    w = p3data.load_wines().set_index("WineID")
    print(f"{args.model} ({rec.setting})")
    print(f"{q['question_id']} | user {q['user_id']} | {len(q['history'])} liked wines | {len(q['exclude'])} excluded | {len(cand)} candidates")
    for k in range(min(args.top, len(ranked))):
        r = w.loc[int(ranked[k])]
        print(f"{k + 1:3d}  {int(ranked[k])}  {scores[k]:.6f}  {r.WineName} ({r.Type}, {r.Country})")


if __name__ == "__main__":
    main()

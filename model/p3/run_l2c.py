"""P3 L2-C: learnable hybrid (LightFM) and strong collaborative baselines (exploratory, validation only).

    LightFM            LF0 identity only / LF1 identity + P2 raw / LF2 identity + P2 processed
    tuned item-KNN     cosine + shrinkage + top-K, then asymmetric cosine
    RP3beta            3-step random walk on the user-item graph
    SLIM-ElasticNet    sparse linear item-item model (optional direction)

Same P1 history, validation questions, candidate masks, ranking rule and evaluator as Gate 1-3.
Stage A: Validation A only, NDCG@10 -> HR@10 -> MRR -> first setting in grid order; freeze
         results/P3_L2C/candidate_config.json (+ .sha256).
         LightFM's common setting for LF0 / LF1 / LF2 is the one selected on LF1 (raw).
Stage B: after the freeze. LightFM is trained with 3 seeds; its per-question metrics are averaged
         over seeds before the paired bootstrap. Seven primary comparisons are fixed in PRIMARY and
         Holm-corrected; everything else is reported as uncorrected exploratory.

Order of commands (repo root):
    <lightfm env>/python model/p3/lightfm_train.py --mode search
    python model/p3/run_l2c.py --stage A
    <lightfm env>/python model/p3/lightfm_train.py --mode final
    python model/p3/run_l2c.py --stage B            # add --write-rankings for full rankings

Earlier gates' outputs are only read.
"""
import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

import collaborative
import ease
import evaluate
import hybrid
import neighbors
import predict
import run_l2 as l2
import run_l2b as l2b
import run_validation as g1
from p3data import ROOT, load_history, sha256_bytes

RES = ROOT / "results" / "P3_L2C"
LFM = RES / "lightfm"
CONFIG, CONFIG_SHA = RES / "candidate_config.json", RES / "candidate_config.sha256"
SEED, N_BOOT = 0, 2000
METRICS = ("NDCG@10", "HR@10", "MRR")
ITERATION = "L2-C (exploratory; Validation A and B have both been used in four earlier rounds)"
LF_VARIANTS = {"LF0": "identity only", "LF1": "identity + P2 raw features", "LF2": "identity + P2 processed features"}
LF_LOSSES, LF_DIMS, LF_EPOCHS, LF_SEEDS = ["warp", "bpr"], [16, 32, 64], [2, 5, 10, 30, 50], [0, 1, 2]
LF_EPOCH_NOTE = ("The planned epoch grid was {10, 30, 50}. The first Stage A run put the best value of every variant at 10, the lower "
                 "edge, with accuracy falling as epochs grew, so {2, 5} were added ONCE and Stage A was rerun. This was done "
                 "before any Validation B evaluation of an L2-C model. No other grid was changed.")
# (name, x, y): fixed before Stage B. Overall NDCG@10 on Validation B, Holm-corrected together.
PRIMARY = [("LightFM processed vs raw", "LF2", "LF1"), ("LightFM metadata vs identity only", "LF2", "LF0"),
           ("LightFM vs item-CF", "LF2", "B1_ItemCF"), ("LightFM vs EASE", "LF2", "EASE"),
           ("tuned item-KNN vs original item-CF", "ItemKNN_Tuned", "B1_ItemCF"),
           ("RP3beta vs item-CF", "RP3beta", "B1_ItemCF"), ("RP3beta vs EASE", "RP3beta", "EASE")]
EXPLORATORY = [("LF1", "LF0"), ("LF0", "B1_ItemCF"), ("LF1", "B1_ItemCF"), ("LF2", "M1_Hybrid_Processed"),
               ("ItemKNN_Tuned", "EASE"), ("RP3beta", "ItemKNN_Tuned"), ("SLIM_ElasticNet", "B1_ItemCF"),
               ("SLIM_ElasticNet", "EASE"), ("EASE", "B1_ItemCF"), ("LF2", "Content_Processed"),
               ("LF2", "RP3beta"), ("LF2", "ItemKNN_Tuned")]


def write_csv(df, name, gz=False):
    l2b._write_csv.__globals__["RES"], keep = RES, l2b._write_csv.__globals__["RES"]
    try:
        l2b._write_csv(df, name, gz)
    finally:
        l2b._write_csv.__globals__["RES"] = keep


def lf_name(v, c, seed):
    return f"{v}_{c['loss']}_d{c['dim']}_e{c['epochs']}_s{seed}.npz"


def lf_scores(b, path, users):
    """[questions, catalog] LightFM scores: item_repr . user_emb + item_bias (user bias does not change the ranking)."""
    z = np.load(path, allow_pickle=False)
    V, bi, U = z["item_repr"].astype(np.float64), z["item_bias"].astype(np.float64), z["user_emb"].astype(np.float64)
    if "user_ids" in z.files:
        users = z["user_ids"]
    urow = {int(u): i for i, u in enumerate(users)}
    S = np.zeros(b.valid.shape)
    for i in range(b.n):
        v = b.valid[i]
        c = b.item_rows[v]
        S[i, v] = V[c] @ U[urow[int(b.user_ids[i])]] + bi[c]
    return S, (V, bi, U, urow)


def prepare():
    ctx = g1.prepare()
    b = ctx["bundle"]
    R, _ = collaborative.build_interactions(load_history(), b.all_ids)
    ctx["R"] = R
    ctx["C"], ctx["n"] = neighbors.co_counts(R)
    lam = l2.load_frozen_config()[0]["ease"]["lambda"]
    t = time.perf_counter()
    ctx["ease_B"] = ease.fit(ease.gram(R), lam)
    ctx["ease_seconds"], ctx["ease_lambda"] = time.perf_counter() - t, lam
    ctx["raw"]["E"] = l2.score_matrix(b, ease.ease_scores, ctx["ease_B"])
    return ctx


def summarize_scores(b, S, ans, rows, tail_ans, with_exposure=True):
    out = l2b.metrics(b, S, ans, rows, tail_ans)
    if with_exposure:
        out.update(evaluate.topk_stats(hybrid.order_matrix(S, b.valid)[0], b, rows))
    return out


def best(df):
    d = df.copy()
    for m in METRICS:
        d[m + "_r"] = d[m].round(12)
    d["_o"] = np.arange(len(d))
    return d.sort_values([m + "_r" for m in METRICS] + ["_o"], ascending=[False] * 3 + [True], kind="stable").iloc[0]


def input_hashes():
    out = l2.input_hashes()
    out["results/P3_L2/candidate_config.json (Gate 2, frozen)"] = {"sha256_bytes": sha256_bytes(l2.CONFIG)}
    out["results/P3_L2B/candidate_config.json (Gate 3, frozen)"] = {"sha256_bytes": sha256_bytes(l2b.CONFIG)}
    return out


# ----------------------------------------------------------------------------- Stage A
def stage_a(ctx):
    b = ctx["bundle"]
    ans = evaluate.load_val_answer_cols(b, half="A")
    rows = b.half == "A"
    tail_ans = np.zeros(b.n, dtype=bool)
    tail_ans[rows] = b.is_tail[ans[rows]]
    ev = lambda S: summarize_scores(b, S, ans, rows, tail_ans)  # noqa: E731
    sm = lambda W: l2.score_matrix(b, neighbors.sum_scores, W)  # noqa: E731
    ref = ev(ctx["raw"]["F"])
    T = {}

    # ---- item-KNN, two stages
    t0 = time.perf_counter()
    knn = []
    for k in neighbors.KNN_TOPK:
        for h in neighbors.KNN_SHRINK:
            knn.append({"stage": 1, "similarity": "cosine", "asym": 0.5, "topk": k or 0, "shrink": h,
                        **ev(sm(neighbors.knn(ctx["C"], ctx["n"], 0.5, h, k)))})
    s1 = best(pd.DataFrame(knn))
    for a in neighbors.KNN_ASYM:
        if a != 0.5:
            knn.append({"stage": 2, "similarity": "asymmetric cosine", "asym": a, "topk": int(s1["topk"]), "shrink": s1["shrink"],
                        **ev(sm(neighbors.knn(ctx["C"], ctx["n"], a, s1["shrink"], int(s1["topk"]) or None)))})
    knn = pd.DataFrame(knn)
    kb = best(knn)
    T["knn_search_seconds"] = time.perf_counter() - t0
    write_csv(knn.assign(split="A"), "tuning_itemknn_A.csv")

    # ---- RP3beta
    t0 = time.perf_counter()
    rp = pd.DataFrame([{"alpha": a, "beta": be, "topk": k or 0, **ev(sm(neighbors.rp3beta(ctx["R"], a, be, k)))}
                       for a in neighbors.RP3_ALPHA for be in neighbors.RP3_BETA for k in neighbors.RP3_TOPK])
    rb = best(rp)
    T["rp3beta_search_seconds"] = time.perf_counter() - t0
    write_csv(rp.assign(split="A"), "tuning_rp3beta_A.csv")

    # ---- SLIM-ElasticNet
    t0 = time.perf_counter()
    sl = []
    for a in neighbors.SLIM_ALPHA:
        for l1 in neighbors.SLIM_L1:
            t = time.perf_counter()
            W, info = neighbors.slim_elasticnet(ctx["R"], a, l1)
            sl.append({"alpha": a, "l1_ratio": l1, **ev(sm(W)), **info, "fit_seconds": time.perf_counter() - t})
    sl = pd.DataFrame(sl)
    sb = best(sl)
    T["slim_search_seconds"] = time.perf_counter() - t0
    write_csv(sl.assign(split="A"), "tuning_slim_A.csv")

    # ---- LightFM (embeddings trained on history by lightfm_train.py --mode search, seed 0)
    users = np.load(LFM / "user_ids.npy")
    log = json.loads((LFM / "train_log_search.json").read_text(encoding="utf-8"))
    lf = []
    for r in log["runs"]:
        S, _ = lf_scores(b, LFM / "search" / r["file"], users)
        lf.append({"variant": r["variant"], "loss": r["loss"], "dim": r["dim"], "epochs": r["epochs"], "seed": r["seed"],
                   **ev(S), "train_seconds": r["train_seconds"]})
    lf = pd.DataFrame(lf)
    write_csv(lf.assign(split="A"), "tuning_lightfm_A.csv")
    pick = lambda d: {k: (int(v) if k != "loss" else v) for k, v in best(d)[["loss", "dim", "epochs"]].items()}  # noqa: E731
    common = pick(lf[lf.variant == "LF1"])
    sep = {v: pick(lf[lf.variant == v]) for v in LF_VARIANTS}
    at = lambda v, c: lf[(lf.variant == v) & (lf.loss == c["loss"]) & (lf.dim == c["dim"]) & (lf.epochs == c["epochs"])].iloc[0]  # noqa: E731

    num = lambda r, keys: {k: (float(r[k]) if isinstance(r[k], (float, np.floating)) else int(r[k]) if isinstance(r[k], (int, np.integer)) else r[k]) for k in keys}  # noqa: E731
    cfg = {
        "name": "P3 L2-C learnable hybrid and strong CF", "iteration": ITERATION,
        "selection_split": f"Validation A (odd question ids), n={int(rows.sum())}",
        "selection_rule": "maximize NDCG@10 on Validation A; ties -> HR@10 -> MRR -> first setting in grid order",
        "tie_break": "WineID ascending (PROVISIONAL, pending P4)", "k": 10,
        "reference_item_cf_on_A": ref,
        "item_knn": {**num(kb, ["similarity", "asym", "shrink"]), "topk": int(kb["topk"]), "topk_note": "0 = all neighbours; top-K kept per candidate (column)",
                     "formula": "W[j,i] = c[j,i] / (n[i]^asym * n[j]^(1-asym) + shrink)", "A_metrics": num(kb, METRICS),
                     "search": "stage 1: cosine, top-K x shrink (20); stage 2: asymmetric exponent at the stage-1 optimum (4)",
                     "grid": {"topk": [k or 0 for k in neighbors.KNN_TOPK], "shrink": neighbors.KNN_SHRINK, "asym": neighbors.KNN_ASYM}},
        "rp3beta": {**num(rb, ["alpha", "beta"]), "topk": int(rb["topk"]), "normalize_rows": True, "topk_note": "0 = all; top-K kept per source wine (row)",
                    "A_metrics": num(rb, METRICS),
                    "grid": {"alpha": neighbors.RP3_ALPHA, "beta": neighbors.RP3_BETA, "topk": [k or 0 for k in neighbors.RP3_TOPK]}},
        "slim_elasticnet": {**num(sb, ["alpha", "l1_ratio"]), "positive": True, "A_metrics": num(sb, METRICS),
                            "grid": {"alpha": neighbors.SLIM_ALPHA, "l1_ratio": neighbors.SLIM_L1}},
        "lightfm": {"variants": LF_VARIANTS, "common": common, "common_selected_on": "LF1 (raw), Validation A, seed 0",
                    "separately_tuned": sep, "seeds_for_final": LF_SEEDS, "fixed": log["fixed"],
                    "metadata_scale": log["metadata_scale"], "item_feature_matrices": log["item_feature_matrices"],
                    "grid": {"loss": LF_LOSSES, "dim": LF_DIMS, "epochs": LF_EPOCHS}, "epoch_grid_note": LF_EPOCH_NOTE,
                    "A_metrics_at_common_seed0": {v: num(at(v, common), METRICS) for v in LF_VARIANTS},
                    "lightfm_version": log["lightfm"]},
        "primary_comparisons_holm": [{"name": n, "x": x, "y": y} for n, x, y in PRIMARY],
        "primary_metric": "overall NDCG@10 on Validation B, paired bootstrap p-value, Holm over the 7 comparisons",
        "ease_lambda_from_gate2": ctx["ease_lambda"],
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED}, "inputs": input_hashes(),
    }
    g1.write_json(cfg, CONFIG)
    digest = sha256_bytes(CONFIG)
    CONFIG_SHA.write_text(f"{digest}  candidate_config.json\n", encoding="utf-8", newline="\n")
    T["settings"] = int(len(knn) + len(rp) + len(sl) + len(lf))
    T["lightfm_search_train_seconds"] = log["total_seconds"]
    g1.write_json(T, RES / "stage_a_timings.json")
    pd.set_option("display.width", 250)
    show = ["HR@10", "NDCG@10", "MRR", "NDCG@10_head", "NDCG@10_tail", "HR@10_tail", "Coverage@10", "TailShare@10"]
    print("item-CF on A:", {k: round(v, 4) for k, v in ref.items()})
    print(knn[["stage", "asym", "topk", "shrink"] + show].to_string(index=False, float_format="%.4f"))
    print(rp[["alpha", "beta", "topk"] + show].to_string(index=False, float_format="%.4f"))
    print(sl[["alpha", "l1_ratio"] + show + ["density", "columns_not_converged", "fit_seconds"]].to_string(index=False, float_format="%.4f"))
    print(lf[["variant", "loss", "dim", "epochs"] + show].to_string(index=False, float_format="%.4f"))
    print("KNN:", cfg["item_knn"]["asym"], cfg["item_knn"]["topk"], cfg["item_knn"]["shrink"], "| RP3:", num(rb, ["alpha", "beta", "topk"]),
          "| SLIM:", num(sb, ["alpha", "l1_ratio"]), "| LightFM common:", common, "sep:", sep)
    print("config frozen, sha256 =", digest)


# ----------------------------------------------------------------------------- Stage B
def load_frozen_config():
    digest = sha256_bytes(CONFIG)
    if CONFIG_SHA.read_text(encoding="utf-8").split()[0] != digest:
        raise RuntimeError("results/P3_L2C/candidate_config.json does not match its frozen SHA256; rerun Stage A")
    return json.loads(CONFIG.read_text(encoding="utf-8")), digest


def compact_lightfm(b, name):
    """Keep only the users that appear in validation questions (small enough to commit). Returns the compact path."""
    full, small = LFM / "final" / name, LFM / "final_compact" / name
    if full.exists():
        z = np.load(full, allow_pickle=False)
        users = np.load(LFM / "user_ids.npy")
        keep = np.isin(users, np.unique(b.user_ids))
        small.parent.mkdir(parents=True, exist_ok=True)
        np.savez(small, item_repr=z["item_repr"], item_bias=z["item_bias"], user_emb=z["user_emb"][keep], user_ids=users[keep])
    if not small.exists():
        raise FileNotFoundError(f"{name}: run lightfm_train.py --mode final first")
    return small


def build_models(ctx, cfg):
    """name -> dict(S_list, family, group, setting, kernel). LightFM entries hold one score matrix per seed."""
    b = ctx["bundle"]
    g1cfg, _ = g1.load_frozen_config()
    M, T = {}, {}
    keep = {"B0_MostPop": "Popularity", "B1_ItemCF": "Item-CF (original)", "Content_Raw": "Feature content",
            "Content_Processed": "Feature content", "M1_Hybrid_Processed": "Gate 1 fixed hybrid"}
    for name, (S, _, desc) in g1.build_models(ctx, g1cfg).items():
        if name in keep:
            M[name] = dict(S_list=[S], family=keep[name], group="reference", setting=desc)
    M["EASE"] = dict(S_list=[ctx["raw"]["E"]], family="EASE", group="reference", setting=f"lambda={ctx['ease_lambda']}", W=ctx["ease_B"])
    T["EASE"] = ctx["ease_seconds"]
    k, r, s = cfg["item_knn"], cfg["rp3beta"], cfg["slim_elasticnet"]
    builders = {
        "ItemKNN_Tuned": (lambda: neighbors.knn(ctx["C"], ctx["n"], k["asym"], k["shrink"], k["topk"] or None), "Item-KNN (tuned)",
                          f"{k['similarity']}, asym={k['asym']:g}, topK={k['topk'] or 'all'}, shrink={k['shrink']:g}"),
        "RP3beta": (lambda: neighbors.rp3beta(ctx["R"], r["alpha"], r["beta"], r["topk"] or None), "RP3beta",
                    f"alpha={r['alpha']:g}, beta={r['beta']:g}, topK={r['topk'] or 'all'}"),
        "SLIM_ElasticNet": (lambda: neighbors.slim_elasticnet(ctx["R"], s["alpha"], s["l1_ratio"])[0], "SLIM-ElasticNet",
                            f"alpha={s['alpha']:g}, l1_ratio={s['l1_ratio']:g}, positive"),
    }
    for name, (fn, fam, setting) in builders.items():
        t = time.perf_counter()
        W = fn()
        T[name] = time.perf_counter() - t
        M[name] = dict(S_list=[l2.score_matrix(b, neighbors.sum_scores, W)], family=fam, group="l2c_collaborative", setting=setting, W=W)
    lf = cfg["lightfm"]
    txt = lambda c: f"{c['loss']}, dim={c['dim']}, epochs={c['epochs']}"  # noqa: E731
    for v, desc in lf["variants"].items():
        for tag, c, group in (("", lf["common"], "l2c_lightfm_common"), ("sep", lf["separately_tuned"][v], "l2c_lightfm_separately_tuned")):
            if tag == "sep" and c == lf["common"]:
                continue
            packs = [lf_scores(b, compact_lightfm(b, lf_name(v, c, s_)), None) for s_ in lf["seeds_for_final"]]
            M[f"{v}{tag}"] = dict(S_list=[p[0] for p in packs], family=f"LightFM ({desc})", group=group,
                                  setting=txt(c) + (" (common, from LF1)" if tag == "" else ""), lf=packs[0][1],
                                  files=[lf_name(v, c, s_) for s_ in lf["seeds_for_final"]])
    ctx["build_seconds"] = T
    return M


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def boot_p(r):
    """Two-sided bootstrap p-value from the share of resampled means above 0 (resolution 1 / n_boot)."""
    s = r["share_boot_above_0"]
    return float(min(1.0, max(2 * min(s, 1 - s), 1.0 / r["n_boot"])))


def stage_b(ctx, write_rankings=False):
    cfg, digest = load_frozen_config()
    if cfg["inputs"] != input_hashes():
        raise RuntimeError("inputs changed since the L2-C config was frozen")
    b = ctx["bundle"]
    ans = evaluate.load_val_answer_cols(b)
    all_rows = np.ones(b.n, dtype=bool)
    splits = {"A": b.half == "A", "B": b.half == "B", "all": all_rows}
    slices = evaluate.slice_masks(b, ans)
    tail_ans = b.is_tail[ans]
    models = build_models(ctx, cfg)

    ranks, orders, pq = {}, {}, {}          # ranks / orders per seed; pq = per-question metrics averaged over seeds
    for name, m in models.items():
        ranks[name], orders[name] = [], []
        for S in m["S_list"]:
            if not np.isfinite(S).all():
                raise FloatingPointError(f"non-finite score in {name}")
            r = evaluate.ranks_from_scores(S, b.valid, ans, all_rows)
            o = hybrid.order_matrix(S, b.valid)
            assert np.array_equal((b.items[o[0]] == b.items[ans][:, None]).argmax(axis=1) + 1, r), name
            ranks[name].append(r)
            orders[name].append(o)
        per = [evaluate.per_question(r) for r in ranks[name]]
        pq[name] = {k: np.mean([p[k] for p in per], axis=0) for k in per[0]}

    main, seedrows, sl = [], [], []
    for name, m in models.items():
        for sp, rows in splits.items():
            per_seed = []
            for si, (r, o) in enumerate(zip(ranks[name], orders[name])):
                tail = rows & slices["tail items"]
                d = {**evaluate.summarize(r[rows]),
                     "NDCG@10_head": evaluate.summarize(r[rows & slices["head items"]])["NDCG@10"],
                     "NDCG@10_tail": evaluate.summarize(r[tail])["NDCG@10"], "HR@10_tail": evaluate.summarize(r[tail])["HR@10"],
                     "tail_hits": float((r[tail] <= 10).sum()), **evaluate.topk_stats(o[0], b, rows)}
                per_seed.append(d)
                if len(m["S_list"]) > 1:
                    seedrows.append({"model": name, "setting": m["setting"], "split": sp, "seed": cfg["lightfm"]["seeds_for_final"][si], **d})
            mean = {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}
            std = {f"{k}_seed_std": (float(np.std([d[k] for d in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0)
                   for k in ("NDCG@10", "HR@10", "NDCG@10_tail")}
            main.append({"model": name, "family": m["family"], "group": m["group"], "setting": m["setting"], "split": sp,
                         "n": int(rows.sum()), "n_seeds": len(per_seed), **mean, **std})
            for sname, smask in slices.items():
                sel = rows & smask
                sl.append({"model": name, "family": m["family"], "group": m["group"], "split": sp, "slice": sname, "n": int(sel.sum()),
                           **{k: float(pq[name][k][sel].mean()) for k in METRICS}})
    main, sl = pd.DataFrame(main), pd.DataFrame(sl)
    write_csv(main, "model_comparison.csv")
    write_csv(sl, "slice_results.csv")
    write_csv(pd.DataFrame(seedrows), "seed_variability.csv")
    old = pd.read_csv(ROOT / "results" / "P3_L2B" / "model_comparison.csv").set_index(["model", "split"])
    reg = max(abs(r[m] - old.loc[(r["model"], r["split"]), m]) for _, r in main[main.group == "reference"].iterrows() for m in METRICS)
    assert reg < 1e-6, f"reference models differ from Gate 3 (max abs diff {reg})"

    write_csv(pd.concat([pd.DataFrame({
        "model": name, "n_seeds": len(models[name]["S_list"]), "question_id": b.qids, "half": b.half,
        "answer_pop_group": np.where(tail_ans, "tail", "head"), "history_len": b.hlen,
        "ground_truth_rank_seed0": ranks[name][0], "HR@10": pq[name]["HR@10"], "NDCG@10": pq[name]["NDCG@10"], "MRR": pq[name]["MRR"]})
        for name in models], ignore_index=True), "per_question_metrics.csv.gz", gz=True)
    write_csv(pd.DataFrame([{"model": name, "question_id": q, "top10_wine_ids": " ".join(map(str, b.items[orders[name][0][0][i, :10]])),
                             "ground_truth_rank": int(ranks[name][0][i])} for name in models for i, q in enumerate(b.qids)]),
              "validation_top10.csv.gz", gz=True)

    # ---- comparisons
    boot = []

    def add(x, y, note, sp, sname):
        sel = splits[sp] & slices[sname]
        for metric in METRICS:
            r = evaluate.paired_bootstrap(pq[x][metric][sel], pq[y][metric][sel], N_BOOT, SEED)
            boot.append({"comparison": f"{x} - {y}", "note": note, "split": sp, "slice": sname, "metric": metric, **r, "p_boot": boot_p(r)})
    for label, x, y in PRIMARY:
        for sname in slices:
            add(x, y, "PRIMARY: " + label, "B", sname)
        for sname in ("overall", "head items", "tail items"):
            add(x, y, "PRIMARY: " + label, "A", sname)
    pairs = list(EXPLORATORY)
    for v in LF_VARIANTS:
        if f"{v}sep" in models:
            pairs += [(f"{v}sep", v), (f"{v}sep", "B1_ItemCF")]
    if "LF2sep" in models or "LF1sep" in models:
        pairs.append(("LF2sep" if "LF2sep" in models else "LF2", "LF1sep" if "LF1sep" in models else "LF1"))
    for x, y in pairs:
        for sname in ("overall", "head items", "tail items"):
            add(x, y, "exploratory (uncorrected)", "B", sname)
        add(x, y, "exploratory (uncorrected)", "A", "overall")
    bd = pd.DataFrame(boot)
    prim = bd[(bd.note.str.startswith("PRIMARY")) & (bd.split == "B") & (bd.slice == "overall") & (bd.metric == "NDCG@10")].copy()
    prim["p_holm"] = holm(prim["p_boot"].to_numpy())
    prim["significant_holm_0.05"] = prim["p_holm"] < 0.05
    ix = bd.set_index(["comparison", "split", "slice", "metric"])
    for key, col in (("head items", "head"), ("tail items", "tail")):
        prim[f"{col}_diff"] = [ix.loc[(c, "B", key, "NDCG@10"), "diff"] for c in prim.comparison]
        prim[f"{col}_ci95_low"] = [ix.loc[(c, "B", key, "NDCG@10"), "ci95_low"] for c in prim.comparison]
        prim[f"{col}_ci95_high"] = [ix.loc[(c, "B", key, "NDCG@10"), "ci95_high"] for c in prim.comparison]
    prim["diff_on_A"] = [ix.loc[(c, "A", "overall", "NDCG@10"), "diff"] for c in prim.comparison]
    prim["A_ci95_low"] = [ix.loc[(c, "A", "overall", "NDCG@10"), "ci95_low"] for c in prim.comparison]
    prim["A_ci95_high"] = [ix.loc[(c, "A", "overall", "NDCG@10"), "ci95_high"] for c in prim.comparison]
    write_csv(prim[["note", "comparison", "diff", "ci95_low", "ci95_high", "p_boot", "p_holm", "significant_holm_0.05", "head_diff",
                    "head_ci95_low", "head_ci95_high", "tail_diff", "tail_ci95_low", "tail_ci95_high", "diff_on_A", "A_ci95_low",
                    "A_ci95_high"]], "primary_comparisons_holm.csv")
    g1.write_json({"method": "paired bootstrap over questions (LightFM: per-question metrics averaged over 3 seeds first), percentile 95% CI",
                   "n_boot": N_BOOT, "seed": SEED, "iteration": ITERATION,
                   "multiple_comparisons": "The 7 PRIMARY comparisons (overall NDCG@10, Validation B) are Holm-corrected in "
                                           "primary_comparisons_holm.csv. Everything else is uncorrected and exploratory.",
                   "results": boot}, RES / "bootstrap_results.json")

    # ---- overall / tail position of every model relative to item-CF (descriptive; Gate 3 thresholds shown, not re-used)
    crit = l2b.CRITERIA
    rel = []
    for name in models:
        if name == "B1_ItemCF":
            continue
        row = {"model": name, "group": models[name]["group"], "setting": models[name]["setting"]}
        for key, sname in (("overall", "overall"), ("head", "head items"), ("tail", "tail items")):
            r = evaluate.paired_bootstrap(pq[name]["NDCG@10"][splits["B"] & slices[sname]], pq["B1_ItemCF"]["NDCG@10"][splits["B"] & slices[sname]], N_BOOT, SEED)
            row.update({f"{key}_diff": r["diff"], f"{key}_ci95_low": r["ci95_low"], f"{key}_ci95_high": r["ci95_high"]})
        row["overall_ci_low_above_minus_delta"] = bool(row["overall_ci95_low"] > -crit["delta_overall_ndcg"])
        row["tail_gain_at_least_epsilon"] = bool(row["tail_diff"] >= crit["epsilon_tail_ndcg"])
        rel.append(row)
    write_csv(pd.DataFrame(rel), "overall_tail_vs_itemcf_B.csv")

    # ---- per-request latency (single-question path) and agreement with the batch ranking
    lat = {}
    for name in ("B1_ItemCF", "EASE", "ItemKNN_Tuned", "RP3beta", "SLIM_ElasticNet", "LF2"):
        m = models[name]
        o, nv = orders[name][0]
        t_all = np.empty(b.n)
        for i in range(b.n):
            v = b.valid[i]
            cand, c, h = b.items[v], b.item_rows[v], b.hist_rows[i]
            t = time.perf_counter()
            if name == "B1_ItemCF":
                s = collaborative.cf_scores(ctx["S"], h, c)
            elif "lf" in m:
                V, bi, U, urow = m["lf"]
                s = V[c] @ U[urow[int(b.user_ids[i])]] + bi[c]
            else:
                s = neighbors.sum_scores(m["W"], h, c)
            ranked = cand[hybrid.rank_order(s, cand)]
            t_all[i] = time.perf_counter() - t
            assert np.array_equal(ranked, b.items[o[i, :nv[i]]]), f"{name}: single-question and batch rankings differ"
        lat[name] = {"latency_ms_mean": float(t_all.mean() * 1e3), "latency_ms_p95": float(np.percentile(t_all, 95) * 1e3)}

    rank_files = {}
    if write_rankings:
        for name in models:
            path = RES / "rankings" / f"validation_rankings_{name}.jsonl.gz"
            predict.write_rankings(path, b, orders[name][0][0], orders[name][0][1], name)
            rank_files[name] = sha256_bytes(path)

    ta = json.loads((RES / "stage_a_timings.json").read_text(encoding="utf-8"))
    flog = json.loads((LFM / "train_log_final.json").read_text(encoding="utf-8")) if (LFM / "train_log_final.json").exists() else None
    lf_train = {}
    if flog:
        for r in flog["runs"]:
            lf_train.setdefault(f"{r['variant']} {r['loss']} d{r['dim']} e{r['epochs']}", []).append(r["train_seconds"])
    g1.write_json({
        "note": "Wall time, one machine, CPU only, single-threaded LightFM. Offline costs are one-off; the latency block is the "
                "per-request cost (score ~900 candidates and sort them, single-question code path, n=4,535).",
        "offline_build_seconds": {"item_cf_original": ctx["T"]["cf_matrix_build_seconds"], **ctx["build_seconds"],
                                  "lightfm_train_per_run_mean": {k: float(np.mean(v)) for k, v in lf_train.items()},
                                  "lightfm_environment": flog and {k: flog[k] for k in ("lightfm", "numpy", "python")}},
        "search_validation_A": ta, "inference_single_question": lat,
        "lightfm_inference_note": "one dot product per candidate with stored embeddings; a new user would need (re)training or fold-in",
        "money_usd": 0, "llm_tokens": 0, "gpu": "none", "environment": g1.environment()}, RES / "cost_log.json")

    det = ["candidate_config.json", "tuning_itemknn_A.csv", "tuning_rp3beta_A.csv", "tuning_lightfm_A.csv", "model_comparison.csv",
           "slice_results.csv", "seed_variability.csv", "bootstrap_results.json", "primary_comparisons_holm.csv",
           "overall_tail_vs_itemcf_B.csv", "per_question_metrics.csv.gz", "validation_top10.csv.gz"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    g1.write_json({
        "experiment": "P3 L2-C learnable hybrid and strong CF, validation only (Gate 4)", "iteration": ITERATION,
        "base_commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "earlier_gates": {"gate1": "dbce92d", "gate2": "431d361", "gate3": "a64a0cf"},
        "commands": ["~/.venvs/hw03-lightfm/bin/python model/p3/lightfm_train.py --mode search", "python model/p3/run_l2c.py --stage A",
                     "~/.venvs/hw03-lightfm/bin/python model/p3/lightfm_train.py --mode final", "python model/p3/run_l2c.py --stage B",
                     "python -m pytest model/p3/tests -q"],
        "full_rankings": "not committed and not written by default; rebuild with `python model/p3/run_l2c.py --stage B --write-rankings`",
        "full_rankings_sha256": rank_files, "answers_of_test_split_read": False, "test_evaluation_run": False,
        "validation_answers_used_for_training": False,
        "frozen_config_sha256": digest, "reference_regression_max_abs_diff_vs_gate3": float(reg), "seed": SEED, "n_boot": N_BOOT,
        "lightfm_final_embeddings_sha256": flog and {r["file"]: r["embeddings_sha256"] for r in flog["runs"]},
        "lightfm_final_note": "results/P3_L2C/lightfm/final_compact/*.npz keep only the users of validation questions; the npz "
                              "container is not byte-deterministic, the arrays are (hashes above are of the full arrays)",
        "inputs": input_hashes(),
        "deterministic_outputs_sha256": {n: sha256_bytes(RES / n) for n in det},
        "not_byte_deterministic": "tuning_slim_A.csv and cost_log.json contain wall-clock timings",
        "models": {n: {k: m[k] for k in ("family", "group", "setting")} | {"n_seeds": len(m["S_list"])} for n, m in models.items()},
        "environment": g1.environment()}, RES / "experiment_manifest.json")

    pd.set_option("display.width", 250)
    cols = ["model", "setting", "n_seeds", "HR@10", "NDCG@10", "NDCG@10_seed_std", "MRR", "NDCG@10_head", "NDCG@10_tail", "HR@10_tail",
            "tail_hits", "Coverage@10", "TailShare@10"]
    print("\nValidation B (n=%d)\n" % splits["B"].sum(), main[main.split == "B"][cols].to_string(index=False, float_format="%.4f"))
    print("\nprimary comparisons (Holm)\n", prim[["note", "diff", "ci95_low", "ci95_high", "p_boot", "p_holm", "tail_diff", "tail_ci95_low",
                                                  "tail_ci95_high", "diff_on_A"]].to_string(index=False, float_format="%.4f"))
    q = bd[(bd.split == "B") & (bd.metric == "NDCG@10") & (bd.note.str.startswith("explor"))]
    print(q.pivot(index="comparison", columns="slice", values="diff").round(4).join(
        q[q.slice == "overall"].set_index("comparison")[["ci95_low", "ci95_high"]].round(4)).to_string())
    print("latency:", {k: round(v["latency_ms_mean"], 3) for k, v in lat.items()}, "| build s:", {k: round(v, 2) for k, v in ctx["build_seconds"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--write-rankings", action="store_true")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    ctx = prepare()
    if args.stage == "A":
        stage_a(ctx)
    else:
        stage_b(ctx, args.write_rankings)


if __name__ == "__main__":
    main()

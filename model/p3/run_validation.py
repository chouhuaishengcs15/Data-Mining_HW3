"""P3-V1 validation experiments, in two separated stages.

Stage A (Validation A = odd question ids only)
    66-point fusion grid for each feature variant, choice of the strict common
    weights (on RAW, alpha >= 0.1) and of the separately tuned weights, then
    FREEZE results/P3/candidate_config.json (+ .sha256).
Stage B (after the freeze)
    load the frozen config, verify its hash, and only then evaluate on
    Validation B: main table, slices, paired bootstrap, component ablation,
    popularity sensitivity, per-question metrics, rankings, score components.
    Nothing computed here changes the config.

Usage (repo root):
    python model/p3/run_validation.py --stage all     # A, freeze, then B
    python model/p3/run_validation.py --stage A
    python model/p3/run_validation.py --stage B       # needs the frozen config
"""
import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import collaborative
import content
import evaluate
import hybrid
import p3data
import predict
import tune
from p3data import DATASET, RESULTS, ROOT, load_bundle, sha256_bytes, sha256_lf

SEED = 0
N_BOOT = 2000
P2_BETAS = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
VARIANTS = ("raw", "processed", "processed_tuned")
CONFIG = RESULTS / "candidate_config.json"
CONFIG_SHA = RESULTS / "candidate_config.sha256"
CACHE = RESULTS / "cache"
FORMAL = ["B0_MostPop", "B1_ItemCF", "Content_Raw", "Content_Processed",
          "B2_ContentPop_Raw", "B2_ContentPop_Processed", "M0_Hybrid_Raw", "M1_Hybrid_Processed"]


def write_csv(df, name, gz=False):
    path = RESULTS / name
    text = df.to_csv(index=False, lineterminator="\n", float_format="%.6f")
    if gz:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            f.write(text.encode("utf-8"))
    else:
        path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def prepare():
    """Offline build: features, item similarity, cached raw + normalized branch scores."""
    T = {}
    t = time.perf_counter()
    bundle = load_bundle("val")
    T["load_questions_seconds"] = time.perf_counter() - t
    feats, T["feature_load_seconds"] = {}, {}
    for v in VARIANTS:
        t = time.perf_counter()
        feats[v], _ = content.load_features(v, bundle.all_ids)
        T["feature_load_seconds"][v] = time.perf_counter() - t
    S, sim_key = predict.get_similarity(bundle.all_ids, timings=T)
    raw = predict.score_matrices(bundle, feats, S, timings=T)
    t = time.perf_counter()
    norm = {k: hybrid.minmax_rows(m, bundle.valid) for k, m in raw.items()}
    T["normalize_seconds"] = time.perf_counter() - t
    for k, m in {**raw, **{k + "_norm": m for k, m in norm.items()}}.items():
        if not np.isfinite(m).all():
            raise FloatingPointError(f"non-finite values in {k}")
    lp = np.log1p(bundle.likes)
    return {"bundle": bundle, "feats": feats, "S": S, "sim_key": sim_key, "raw": raw, "norm": norm,
            "pop01": lp / lp.max(), "T": T}


def b2_scores(ctx, variant, beta):
    """P2's Content+Pop formula (kept as is, including its 1e-6 popularity term)."""
    return ctx["raw"][f"C_{variant}"] + (beta + 1e-6) * ctx["pop01"][None, :]


def input_hashes():
    files = {f"data/dataset/{n}": DATASET / n for n in
             ("history.csv", "catalog.csv", "wines.csv", "val_questions.jsonl", "val_answers.jsonl")}
    out = {k: {"sha256_lf": sha256_lf(p)} for k, p in files.items()}
    for v in ("raw", "processed"):
        p = ROOT / "EDA" / "processed" / f"item_features_{v}.npz"
        out[f"EDA/processed/{p.name}"] = {"sha256_bytes": sha256_bytes(p)}
    return out


# ----------------------------------------------------------------------------- Stage A
def stage_a(ctx):
    b, norm, T = ctx["bundle"], ctx["norm"], ctx["T"]
    ans_a = evaluate.load_val_answer_cols(b, half="A")   # Validation B answers stay hidden
    rows_a = b.half == "A"
    t = time.perf_counter()
    grids = []
    best = {}
    for v in VARIANTS:
        g = tune.grid_search(norm[f"C_{v}"], norm["F"], norm["P"], b.valid, ans_a, rows_a)
        g.insert(0, "variant", v)
        g.insert(1, "split", "A")
        grids.append(g)
        best[v] = tune.select(g)
    T["grid_search_seconds"] = time.perf_counter() - t
    T["grid_search_evaluations"] = int(sum(len(g) for g in grids))
    raw_grid = grids[0]
    common = tune.select(raw_grid, min_a=1)
    write_csv(pd.concat(grids, ignore_index=True), "validation_grid_search.csv")

    betas = {}
    for v in VARIANTS:  # P2's beta grid, chosen on A under the common evaluator
        ndcg = [evaluate.summarize(evaluate.ranks_from_scores(b2_scores(ctx, v, be), b.valid, ans_a, rows_a))["NDCG@10"]
                for be in P2_BETAS]
        betas[v] = P2_BETAS[int(np.argmax(ndcg))]

    cfg = {
        "name": "P3-V1 fixed-weight hybrid (Content + Item-CF + Popularity)",
        "selection_split": f"Validation A (odd question ids), n={int(rows_a.sum())}",
        "selection_rule": tune.SELECTION_RULE,
        "k": 10,
        "grid": "alpha, beta, gamma in {0.0, 0.1, ..., 1.0}, sum 1 (66 integer triples / 10)",
        "normalization": "per-question min-max over that question's candidates; branch set to 0 if max-min <= 1e-12",
        "tie_break": "WineID ascending (PROVISIONAL, pending P4)",
        "content": {"pooling": "uniform mean of liked-wine vectors, then L2", "recency": 0,
                    "processed_field_weights": "P2 DEFAULT_WEIGHTS",
                    "processed_tuned_field_weights": content.p2_tuned_weights()},
        "item_cf": collaborative.PARAMS,
        "popularity": "log(1 + HistoryLikes), history before 2020 only",
        "strict_common_weights": {**common, "selected_on": "raw hybrid, Validation A",
                                  "constraint": "alpha >= 0.1",
                                  "applies_to": ["M0_Hybrid_Raw", "M1_Hybrid_Processed"]},
        "unrestricted_best_on_A": best,
        "separately_tuned_weights": {v: best[v] for v in VARIANTS},
        "b2_content_pop_beta_on_A": betas,
        "b2_beta_grid": P2_BETAS,
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED},
        "inputs": input_hashes(),
        "item_similarity_cache_key": ctx["sim_key"],
    }
    write_json(cfg, CONFIG)
    digest = sha256_bytes(CONFIG)
    CONFIG_SHA.write_text(f"{digest}  candidate_config.json\n", encoding="utf-8", newline="\n")
    CACHE.mkdir(parents=True, exist_ok=True)
    write_json(T, CACHE / "stage_a_timings.json")
    print("Stage A done. strict common weights (alpha, beta, gamma) =",
          (common["alpha"], common["beta"], common["gamma"]), "| A:", common["A_metrics"])
    print("unrestricted best on A:", {v: (best[v]["int"], round(best[v]["A_metrics"]["NDCG@10"], 4)) for v in VARIANTS})
    print("config frozen, sha256 =", digest)


# ----------------------------------------------------------------------------- Stage B
def load_frozen_config():
    digest = sha256_bytes(CONFIG)
    if CONFIG_SHA.read_text(encoding="utf-8").split()[0] != digest:
        raise RuntimeError("candidate_config.json does not match its frozen SHA256; rerun Stage A")
    return json.loads(CONFIG.read_text(encoding="utf-8")), digest


def build_models(ctx, cfg):
    """name -> (score matrix, group, description). Every model uses the same evaluator."""
    raw, norm = ctx["raw"], ctx["norm"]
    w = tuple(cfg["strict_common_weights"]["int"])
    sep = {v: tuple(cfg["separately_tuned_weights"][v]["int"]) for v in VARIANTS}
    be = cfg["b2_content_pop_beta_on_A"]
    hyb = lambda v, wt: hybrid.fuse(norm[f"C_{v}"], norm["F"], norm["P"], wt)  # noqa: E731
    wtxt = lambda wt: "alpha/beta/gamma=" + "/".join(f"{x / 10:.1f}" for x in wt)  # noqa: E731
    return {
        "B0_MostPop": (raw["P"], "baseline", "log(1+HistoryLikes)"),
        "B1_ItemCF": (raw["F"], "baseline", "item-based CF, mean cosine to liked wines"),
        "Content_Raw": (raw["C_raw"], "baseline", "content cosine, raw features"),
        "Content_Processed": (raw["C_processed"], "baseline", "content cosine, processed features (default weights)"),
        "B2_ContentPop_Raw": (b2_scores(ctx, "raw", be["raw"]), "baseline", f"P2 formula, beta={be['raw']}"),
        "B2_ContentPop_Processed": (b2_scores(ctx, "processed", be["processed"]), "baseline",
                                    f"P2 formula, beta={be['processed']}"),
        "M0_Hybrid_Raw": (hyb("raw", w), "strict_controlled", wtxt(w) + " (common)"),
        "M1_Hybrid_Processed": (hyb("processed", w), "strict_controlled", wtxt(w) + " (common)"),
        "M0sep_Hybrid_Raw": (hyb("raw", sep["raw"]), "separately_tuned", wtxt(sep["raw"])),
        "M1sep_Hybrid_Processed": (hyb("processed", sep["processed"]), "separately_tuned", wtxt(sep["processed"])),
        "X_Content_ProcessedTuned": (raw["C_processed_tuned"], "extra_p2_tuned_features",
                                     "content cosine, P2 field weights tuned on A"),
        "X_B2_ContentPop_ProcessedTuned": (b2_scores(ctx, "processed_tuned", be["processed_tuned"]),
                                           "extra_p2_tuned_features", f"P2 formula, beta={be['processed_tuned']}"),
        "X_Hybrid_ProcessedTuned_common": (hyb("processed_tuned", w), "extra_p2_tuned_features", wtxt(w) + " (common)"),
        "X_Hybrid_ProcessedTuned_sep": (hyb("processed_tuned", sep["processed_tuned"]), "extra_p2_tuned_features",
                                        wtxt(sep["processed_tuned"])),
    }


def stage_b(ctx):
    cfg, digest = load_frozen_config()
    b, raw, norm, T = ctx["bundle"], ctx["raw"], ctx["norm"], ctx["T"]
    if cfg["inputs"] != input_hashes() or cfg["item_similarity_cache_key"] != ctx["sim_key"]:
        raise RuntimeError("inputs changed since the config was frozen")
    ans = evaluate.load_val_answer_cols(b)               # first time B answers are read
    all_rows = np.ones(b.n, dtype=bool)
    splits = {"A": b.half == "A", "B": b.half == "B", "all": all_rows}
    slices = evaluate.slice_masks(b, ans)
    models = build_models(ctx, cfg)

    ranks, orders, pq = {}, {}, {}
    t = time.perf_counter()
    for name, (S, _, _) in models.items():
        if not np.isfinite(S).all():
            raise FloatingPointError(f"non-finite score in {name}")
        ranks[name] = evaluate.ranks_from_scores(S, b.valid, ans, all_rows)
        orders[name] = hybrid.order_matrix(S, b.valid)
        pq[name] = evaluate.per_question(ranks[name])
        # the full ranking and the vectorized rank must agree
        pos = (b.items[orders[name][0]] == b.items[ans][:, None]).argmax(axis=1) + 1
        assert np.array_equal(pos, ranks[name]), name
    T["evaluate_and_rank_all_models_seconds"] = time.perf_counter() - t

    # ---- main table and slices
    main, sl = [], []
    for name, (_, group, desc) in models.items():
        for sp, rows in splits.items():
            m = evaluate.summarize(ranks[name][rows])
            tk = evaluate.topk_stats(orders[name][0], b, rows)
            head = evaluate.summarize(ranks[name][rows & slices["head items"]])["NDCG@10"]
            tail = evaluate.summarize(ranks[name][rows & slices["tail items"]])["NDCG@10"]
            main.append({"model": name, "group": group, "setting": desc, "split": sp, "n": int(rows.sum()),
                         **m, "NDCG@10_head": head, "NDCG@10_tail": tail, **tk})
            for sname, smask in slices.items():
                sel = rows & smask
                sl.append({"model": name, "group": group, "split": sp, "slice": sname, "n": int(sel.sum()),
                           **evaluate.summarize(ranks[name][sel])})
    main, sl = pd.DataFrame(main), pd.DataFrame(sl)
    write_csv(main, "validation_results.csv")
    write_csv(sl, "validation_slice_results.csv")

    # ---- per-question metrics (for P4 / P5 paired analysis)
    tail_ans = b.is_tail[ans]
    per_q = pd.concat([pd.DataFrame({
        "model": name, "question_id": b.qids, "user_id": b.user_ids, "half": b.half,
        "answer_pop_group": np.where(tail_ans, "tail", "head"), "history_len": b.hlen,
        "n_candidates": b.valid.sum(axis=1), "ground_truth_rank": ranks[name],
        "HR@10": pq[name]["HR@10"].astype(int), "NDCG@10": pq[name]["NDCG@10"], "MRR": pq[name]["MRR"]})
        for name in models], ignore_index=True)
    write_csv(per_q, "per_question_metrics.csv.gz", gz=True)

    # ---- paired bootstrap
    pairs = [("M1_Hybrid_Processed", "M0_Hybrid_Raw", "STRICT CONTROLLED: same model and weights, only the features differ"),
             ("M1sep_Hybrid_Processed", "M0sep_Hybrid_Raw", "separately tuned weights (not a controlled comparison)"),
             ("Content_Processed", "Content_Raw", "content only"),
             ("B2_ContentPop_Processed", "B2_ContentPop_Raw", "P2 formula, beta tuned per variant"),
             ("M1_Hybrid_Processed", "B2_ContentPop_Processed", "hybrid vs P2 content+pop"),
             ("M1_Hybrid_Processed", "B1_ItemCF", "hybrid vs item-CF"),
             ("M1_Hybrid_Processed", "B0_MostPop", "hybrid vs MostPop")]
    t = time.perf_counter()
    boot = []
    for x, y, note in pairs:
        for sp in ("B", "A", "all"):
            for sname, smask in slices.items():
                if x != "M1_Hybrid_Processed" or y != "M0_Hybrid_Raw":
                    if sname not in ("overall", "head items", "tail items") or sp != "B":
                        continue
                sel = splits[sp] & smask
                for metric in ("NDCG@10", "HR@10", "MRR"):
                    r = evaluate.paired_bootstrap(pq[x][metric][sel], pq[y][metric][sel], N_BOOT, SEED)
                    boot.append({"comparison": f"{x} - {y}", "note": note, "split": sp, "slice": sname,
                                 "metric": metric, **r})
    T["bootstrap_seconds"] = time.perf_counter() - t
    write_json({"method": "paired bootstrap over questions, percentile 95% CI",
                "n_boot": N_BOOT, "seed": SEED,
                "caution": "Validation B was already used by P2; it is not an independent test set.",
                "results": boot}, RESULTS / "bootstrap_results.json")

    # ---- component ablation on the frozen weights (no re-tuning)
    w = tuple(cfg["strict_common_weights"]["int"])
    abl = []
    for model, v in (("M1_Hybrid_Processed", "processed"), ("M0_Hybrid_Raw", "raw")):
        full = pq[model]
        for label, wt in (("full", w), ("w/o content", (0, w[1], w[2])), ("w/o item-CF", (w[0], 0, w[2])),
                          ("w/o popularity", (w[0], w[1], 0))):
            base = {"model": model, "ablation": label, "weights_before_renorm": "/".join(map(str, wt))}
            if sum(wt) == 0:
                abl.append({**base, "status": "not applicable (no remaining weight)"})
                continue
            if label != "full" and wt == w:
                abl.append({**base, "status": "not applicable (branch already has zero weight)"})
                continue
            r = evaluate.ranks_from_scores(hybrid.fuse(norm[f"C_{v}"], norm["F"], norm["P"], wt), b.valid, ans, all_rows)
            q = evaluate.per_question(r)
            for sp in ("A", "B"):
                for sname in ("overall", "head items", "tail items"):
                    sel = splits[sp] & slices[sname]
                    row = {**base, "status": "ok", "weights_applied": "/".join(f"{x / sum(wt):.3f}" for x in wt),
                           "split": sp, "slice": sname, "n": int(sel.sum()), **evaluate.summarize(r[sel])}
                    if label != "full":
                        d = evaluate.paired_bootstrap(full["NDCG@10"][sel], q["NDCG@10"][sel], N_BOOT, SEED)
                        row.update({"NDCG@10_full_minus_ablated": d["diff"], "ci95_low": d["ci95_low"],
                                    "ci95_high": d["ci95_high"]})
                    abl.append(row)
    write_csv(pd.DataFrame(abl), "validation_ablation_results.csv")

    # ---- popularity-weight sensitivity (alpha:beta ratio of the frozen weights kept)
    sens = []
    for model, v in (("M0_Hybrid_Raw", "raw"), ("M1_Hybrid_Processed", "processed")):
        for g in range(11):
            rest = 10 - g
            wt = (rest * w[0] / (w[0] + w[1]), rest * w[1] / (w[0] + w[1]), g) if w[0] + w[1] > 0 else (0, 0, 10)
            S = hybrid.fuse(norm[f"C_{v}"], norm["F"], norm["P"], wt)
            r = evaluate.ranks_from_scores(S, b.valid, ans, all_rows)
            order, _ = hybrid.order_matrix(S, b.valid)
            for sp in ("A", "B"):
                rows = splits[sp]
                sens.append({"model": model, "split": sp, "gamma": g / 10, "alpha": wt[0] / 10, "beta": wt[1] / 10,
                             **evaluate.summarize(r[rows]),
                             "NDCG@10_head": evaluate.summarize(r[rows & slices["head items"]])["NDCG@10"],
                             "NDCG@10_tail": evaluate.summarize(r[rows & slices["tail items"]])["NDCG@10"],
                             "HR@10_tail": evaluate.summarize(r[rows & slices["tail items"]])["HR@10"],
                             **evaluate.topk_stats(order, b, rows)})
    write_csv(pd.DataFrame(sens), "validation_popularity_sensitivity.csv")

    # ---- the 66-grid on B, computed AFTER the freeze, descriptive only
    gb = []
    for v in VARIANTS:
        g = tune.grid_search(norm[f"C_{v}"], norm["F"], norm["P"], b.valid, ans, splits["B"])
        g.insert(0, "variant", v)
        g.insert(1, "split", "B (post-freeze, not used for selection)")
        gb.append(g)
    write_csv(pd.concat(gb, ignore_index=True), "validation_grid_search_B_postfreeze.csv")

    # ---- rankings (full candidate ranking for every formal model)
    t = time.perf_counter()
    rank_files = {}
    for name in models:
        path = RESULTS / "rankings" / f"validation_rankings_{name}.jsonl.gz"
        predict.write_rankings(path, b, orders[name][0], orders[name][1], name)
        rank_files[name] = path
    T["write_rankings_seconds"] = time.perf_counter() - t
    # Top-10 of every model in one small file
    top = []
    for name in models:
        o = orders[name][0]
        for i, q in enumerate(b.qids):
            top.append({"model": name, "question_id": q, "user_id": int(b.user_ids[i]),
                        "top10_wine_ids": " ".join(map(str, b.items[o[i, :10]])),
                        "ground_truth_rank": int(ranks[name][i])})
    write_csv(pd.DataFrame(top), "validation_top10.csv.gz", gz=True)

    # ---- branch scores for case studies: union of the formal models' top-10 + the ground truth
    keep = np.zeros(b.valid.shape, dtype=bool)
    rows_idx = np.arange(b.n)[:, None]
    for name in FORMAL:
        keep[rows_idx, orders[name][0][:, :10]] = True
    keep[np.arange(b.n), ans] = True
    qi, ci = np.nonzero(keep)
    pos = {}
    for name in ("M0_Hybrid_Raw", "M1_Hybrid_Processed"):
        p = np.empty_like(orders[name][0])
        p[rows_idx, orders[name][0]] = np.arange(1, p.shape[1] + 1)[None, :]
        pos[name] = p
    comp = pd.DataFrame({
        "question_id": np.array(b.qids)[qi], "user_id": b.user_ids[qi], "WineID": b.items[ci],
        "is_ground_truth": (ci == ans[qi]).astype(int), "pop_group": np.where(b.is_tail[ci], "tail", "head"),
        "C_raw": raw["C_raw"][qi, ci], "C_processed": raw["C_processed"][qi, ci],
        "F_itemcf": raw["F"][qi, ci], "P_logpop": raw["P"][qi, ci],
        "C_raw_norm": norm["C_raw"][qi, ci], "C_processed_norm": norm["C_processed"][qi, ci],
        "F_norm": norm["F"][qi, ci], "P_norm": norm["P"][qi, ci],
        "score_M0": models["M0_Hybrid_Raw"][0][qi, ci], "score_M1": models["M1_Hybrid_Processed"][0][qi, ci],
        "rank_M0": pos["M0_Hybrid_Raw"][qi, ci], "rank_M1": pos["M1_Hybrid_Processed"][qi, ci]})
    write_csv(comp, "validation_score_components.csv.gz", gz=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / "validation_score_matrices.npz", question_ids=np.array(b.qids), wine_ids=b.items,
                        valid=b.valid, **{k: m.astype(np.float32) for k, m in raw.items()})

    # ---- per-request latency with the single-question API (M1), and its agreement with the batch path
    rec = predict.HybridRecommender.build("processed", w, S=ctx["S"])
    lat = np.empty(b.n)
    o1, n1 = orders["M1_Hybrid_Processed"]
    for i in range(b.n):
        cand = b.candidates(i)
        t = time.perf_counter()
        ranked, _ = rec.recommend(b.hist[i], cand)
        lat[i] = time.perf_counter() - t
        assert np.array_equal(ranked, b.items[o1[i, :n1[i]]]), "single-question and batch rankings differ"

    # ---- cost log
    ta_path = CACHE / "stage_a_timings.json"
    ta = json.loads(ta_path.read_text(encoding="utf-8")) if ta_path.exists() else {}
    p2_cost = json.loads((ROOT / "EDA" / "processed" / "cost_log.json").read_text(encoding="utf-8"))
    sm = T["score_matrix_seconds"]
    cost = {
        "note": "Wall time on one machine, one Python process, CPU only (NumPy BLAS may use several threads). Offline build and tuning are one-off costs; "
                "per-request cost is the latency block. Grid search is NOT part of per-request cost.",
        "offline_build": {
            "p2_feature_engineering_seconds_reported_by_P2": p2_cost.get("total_seconds"),
            "feature_loading_seconds": T["feature_load_seconds"],
            "feature_loading_note": "raw / processed are read from P2's npz; processed_tuned is rebuilt with wine_kg.item_features",
            "cf_matrix_build_seconds": T["cf_matrix_build_seconds"],
            "cf_matrix": T["cf_interactions"],
            "load_questions_seconds": T["load_questions_seconds"],
        },
        "tuning_validation_A": {
            "grid_search_seconds": ta.get("grid_search_seconds", T.get("grid_search_seconds")),
            "weight_settings_evaluated": ta.get("grid_search_evaluations", T.get("grid_search_evaluations")),
            "note": "3 feature variants x 66 weight triples, on cached branch scores",
        },
        "batch_scoring_all_4535_validation_questions": {
            "content_seconds_per_variant": {k[2:]: v for k, v in sm.items() if k.startswith("C_")},
            "item_cf_seconds": sm["F"],
            "normalize_seconds": T["normalize_seconds"],
            "evaluate_and_rank_14_models_seconds": T["evaluate_and_rank_all_models_seconds"],
        },
        "inference_M1_single_question_api": {
            "questions": int(b.n), "total_seconds": float(lat.sum()),
            "latency_ms_mean": float(lat.mean() * 1e3), "latency_ms_p50": float(np.percentile(lat, 50) * 1e3),
            "latency_ms_p95": float(np.percentile(lat, 95) * 1e3), "latency_ms_max": float(lat.max() * 1e3),
            "includes": "profile, content cosine, CF lookup, popularity, 3 min-max, fusion, full sort of ~900 candidates",
        },
        "analysis": {"bootstrap_seconds": T["bootstrap_seconds"], "write_rankings_seconds": T["write_rankings_seconds"]},
        "money_usd": 0, "llm_tokens": 0, "gpu": "none",
        "environment": environment(),
    }
    write_json(cost, RESULTS / "cost_log.json")

    # ---- manifest
    det = ["candidate_config.json", "validation_grid_search.csv", "validation_results.csv",
           "validation_slice_results.csv", "validation_ablation_results.csv",
           "validation_popularity_sensitivity.csv", "validation_grid_search_B_postfreeze.csv",
           "bootstrap_results.json", "per_question_metrics.csv.gz", "validation_top10.csv.gz",
           "validation_score_components.csv.gz"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    manifest = {
        "experiment": "P3-V1 fixed hybrid, validation only (Gate 1)",
        "base_commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "commands": ["python model/p3/check_data_p3.py", "python model/p3/reproduce_p2.py",
                     "python model/p3/run_validation.py --stage all", "python -m pytest model/p3/tests -q"],
        "answers_of_test_split_read": False, "test_evaluation_run": False,
        "splits": {"A": "odd question ids, tuning", "B": "even question ids, reporting (already used by P2)"},
        "frozen_config_sha256": digest, "seed": SEED, "n_boot": N_BOOT,
        "inputs": input_hashes(),
        "inputs_note": "sha256_lf = text with CRLF folded to LF; equals the committed git blob and data/dataset/SHA256SUMS. "
                       "The working tree has CRLF line endings. Test answers are not hashed because they are not opened.",
        "item_similarity_cache": {"path": "results/P3/cache/item_similarity.npz (not committed)", "key": ctx["sim_key"],
                                  "key_inputs": "history.csv sha256_lf + item index + collaborative.PARAMS"},
        "deterministic_outputs_sha256": {n: sha256_bytes(RESULTS / n) for n in det},
        "full_rankings_sha256": {n: sha256_bytes(p) for n, p in rank_files.items()},
        "full_rankings_note": "results/P3/rankings/*.jsonl.gz, gzip written with mtime=0; rebuild with run_validation.py --stage B",
        "environment": environment(),
    }
    write_json(manifest, RESULTS / "experiment_manifest.json")

    show = main[main["split"] == "B"][["model", "group", "HR@10", "NDCG@10", "MRR", "NDCG@10_tail", "Coverage@10", "TailShare@10"]]
    pd.set_option("display.width", 220)
    print("\nValidation B (n=%d), common evaluator\n" % splits["B"].sum(), show.to_string(index=False, float_format="%.4f"))
    strict = [r for r in boot if r["comparison"].startswith("M1_Hybrid_Processed - M0") and r["split"] == "B" and r["slice"] == "overall"]
    print("\nstrict M1 - M0 on B:", [(r["metric"], round(r["diff"], 4), round(r["ci95_low"], 4), round(r["ci95_high"], 4)) for r in strict])
    print("latency ms mean/p95:", round(cost["inference_M1_single_question_api"]["latency_ms_mean"], 3),
          round(cost["inference_M1_single_question_api"]["latency_ms_p95"], 3))


def environment():
    import scipy
    cpu = ""
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "platform": platform.platform(), "cpu": cpu,
            "note": "P2 pins pandas==3.1.1 (EDA/requirements.txt); this run used the versions listed here."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "all"], default="all")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    ctx = prepare()
    if args.stage in ("A", "all"):
        stage_a(ctx)
    if args.stage in ("B", "all"):
        stage_b(ctx)


if __name__ == "__main__":
    main()

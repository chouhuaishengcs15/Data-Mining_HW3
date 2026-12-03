"""P3 L2-D: feature-enhanced EASE (CEASE-style, FEASE-inspired). Last model experiment; validation only.

Hypothesis (tested, not assumed): putting P2's metadata into EASE's item-item learning problem,
G = R^T R + eta X X^T + lambda I, improves overall and tail NDCG@10 together, and the processed
features do so more than the raw ones.

Fixed in advance
    lambda = 300 (Gate 2), rho grid = fease.RHOS, eta = rho * mean diag(R^T R) / mean diag(X X^T)
    criteria of Gate 3, unchanged: reference item-CF, delta = 0.005 (overall), epsilon = 0.005 (tail)
    PRIMARY selection on Validation A, on the RAW variant (same rule as L2-B):
        rho > 0 with overall NDCG@10 >= item-CF - delta; highest tail NDCG@10; ties -> overall -> smaller rho
    SECONDARY selection: rho > 0 with the highest overall NDCG@10 (ties -> HR@10 -> MRR -> smaller rho)
    one scale correction, decided here and not after looking at results: if a selected rho is the
    largest value of the grid, the grid is extended once by fease.RHO_EXTENSION and selection is redone.
The raw / processed pair always shares the rho selected on raw. Everything is saved, not only the best.

Usage (repo root):
    python model/p3/run_l2d.py --stage all
Earlier gates' outputs are only read. This is the last model experiment of P3.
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
import fease
import hybrid
import predict
import run_l2 as l2
import run_l2b as l2b
import run_l2c as l2c
import run_validation as g1
from p3data import ROOT, load_history, sha256_bytes

RES = ROOT / "results" / "P3_L2D"
CONFIG, CONFIG_SHA = RES / "candidate_config.json", RES / "candidate_config.sha256"
SEED, N_BOOT = 0, 2000
METRICS = ("NDCG@10", "HR@10", "MRR")
CRITERIA = l2b.CRITERIA                       # Gate 3 thresholds, unchanged
ITERATION = "L2-D (exploratory; Validation A and B have both been used in five earlier rounds)"


def write_csv(df, name, gz=False):
    g = l2b._write_csv.__globals__
    keep, g["RES"] = g["RES"], RES
    try:
        l2b._write_csv(df, name, gz)
    finally:
        g["RES"] = keep


def prepare():
    ctx = g1.prepare()
    b = ctx["bundle"]
    R, _ = collaborative.build_interactions(load_history(), b.all_ids)
    T = {}
    t = time.perf_counter()
    ctx["G"] = ease.gram(R)
    T["gram_RtR_seconds"] = time.perf_counter() - t
    ctx["K"], T["feature_gram_seconds"] = {}, {}
    for v in ("raw", "processed"):
        t = time.perf_counter()
        ctx["K"][v] = fease.feature_gram(ctx["feats"][v])
        T["feature_gram_seconds"][v] = time.perf_counter() - t
    ctx["B_cache"], ctx["S_cache"], ctx["fit_seconds"] = {}, {}, {}
    ctx["T4"] = T
    return ctx


def model(ctx, variant, rho):
    """(B, score matrix) of the feature-enhanced EASE; cached. rho = 0 is plain EASE for either variant."""
    key = (variant if rho else "none", float(rho))
    if key not in ctx["B_cache"]:
        t = time.perf_counter()
        ctx["B_cache"][key] = fease.fit(ctx["G"], ctx["K"][variant], rho)
        ctx["fit_seconds"][f"{key[0]}_{rho:g}"] = time.perf_counter() - t
        ctx["S_cache"][key] = l2.score_matrix(ctx["bundle"], ease.ease_scores, ctx["B_cache"][key])
    return ctx["B_cache"][key], ctx["S_cache"][key]


def grid(ctx, ans, rows, split, rhos):
    b = ctx["bundle"]
    tail_ans = np.zeros(b.n, dtype=bool)
    tail_ans[rows] = b.is_tail[ans[rows]]
    out = []
    for v in ("raw", "processed"):
        for rho in rhos:
            _, S = model(ctx, v, rho)
            out.append({"split": split, "variant": v, "rho": rho, "eta": fease.eta_from_rho(ctx["G"], ctx["K"][v], rho),
                        **l2c.summarize_scores(b, S, ans, rows, tail_ans)})
    return pd.DataFrame(out), l2c.summarize_scores(b, ctx["raw"]["F"], ans, rows, tail_ans)


def select_primary(df, ref):
    """Gate 3 rule. Returns (row or None, annotated table)."""
    d = df.copy()
    d["feasible"] = (d["NDCG@10"] >= ref["NDCG@10"] - CRITERIA["delta_overall_ndcg"]) & (d["rho"] > 0)
    d["overall_diff_vs_itemcf"] = d["NDCG@10"] - ref["NDCG@10"]
    d["tail_gain_vs_itemcf"] = d["NDCG@10_tail"] - ref["NDCG@10_tail"]
    d["meets_tail_target"] = d["tail_gain_vs_itemcf"] >= CRITERIA["epsilon_tail_ndcg"]
    f = d[d["feasible"]].copy()
    if f.empty:
        return None, d
    f["t"], f["o"] = f["NDCG@10_tail"].round(12), f["NDCG@10"].round(12)
    return f.sort_values(["t", "o", "rho"], ascending=[False, False, True], kind="stable").iloc[0], d


def select_secondary(df):
    d = df[df["rho"] > 0].copy()
    for m in METRICS:
        d[m + "_r"] = d[m].round(12)
    return d.sort_values([m + "_r" for m in METRICS] + ["rho"], ascending=[False] * 3 + [True], kind="stable").iloc[0]


# ----------------------------------------------------------------------------- Stage A
def stage_a(ctx):
    b = ctx["bundle"]
    ans = evaluate.load_val_answer_cols(b, half="A")
    rows = b.half == "A"
    t0 = time.perf_counter()
    rhos, extended = list(fease.RHOS), False
    while True:
        tab, ref = grid(ctx, ans, rows, "A", rhos)
        sel = {}
        for v in ("raw", "processed"):
            p, d = select_primary(tab[tab.variant == v], ref)
            sel[v] = {"primary": p, "secondary": select_secondary(tab[tab.variant == v]), "table": d}
        picked = [sel["raw"]["primary"]["rho"] if sel["raw"]["primary"] is not None else None, sel["raw"]["secondary"]["rho"]]
        if not extended and max(rhos) in picked:
            rhos, extended = rhos + fease.RHO_EXTENSION, True
            continue
        break
    tab = pd.concat([sel[v]["table"] for v in ("raw", "processed")], ignore_index=True)
    rec = lambda r: None if r is None else {"rho": float(r["rho"]), "eta": float(r["eta"]),  # noqa: E731
                                            "A_overall_NDCG@10": float(r["NDCG@10"]), "A_tail_NDCG@10": float(r["NDCG@10_tail"]),
                                            "A_overall_diff_vs_itemcf": float(r["NDCG@10"] - ref["NDCG@10"]),
                                            "A_tail_gain_vs_itemcf": float(r["NDCG@10_tail"] - ref["NDCG@10_tail"]),
                                            "A_meets_tail_target": bool(r["NDCG@10_tail"] - ref["NDCG@10_tail"] >= CRITERIA["epsilon_tail_ndcg"])}
    prim, sec = rec(sel["raw"]["primary"]), rec(sel["raw"]["secondary"])
    tab["selected_primary_common"] = (tab["rho"] == prim["rho"]) if prim else False
    tab["selected_secondary_common"] = tab["rho"] == sec["rho"]
    write_csv(tab, "tuning_validation_A.csv")
    ease_a = tab[(tab.variant == "raw") & (tab.rho == 0)].iloc[0]
    cfg = {
        "name": "P3 L2-D feature-enhanced EASE (CEASE-style, FEASE-inspired adaptation; not a FEASE reproduction)",
        "iteration": ITERATION,
        "objective": "||R - RB||^2 + eta ||X^T - X^T B||^2 + lambda ||B||^2, diag(B) = 0",
        "closed_form": "G = R^T R + eta X X^T + lambda I; P = G^-1; B[i,j] = -P[i,j]/P[j,j]; B[j,j] = 0; score = r_u B",
        "lambda": fease.LAMBDA, "lambda_source": "Gate 2 EASE, not re-tuned",
        "scale_rule": "eta = rho * mean(diag(R^T R)) / mean(diag(X X^T)); same rule and same rho for raw and processed",
        "scale_values": {"mean_diag_RtR": float(np.mean(np.diag(ctx["G"]))),
                         **{f"mean_diag_XXt_{v}": float(np.mean(np.diag(ctx["K"][v]))) for v in ("raw", "processed")},
                         **{f"mean_offdiag_XXt_{v}": float((ctx["K"][v].sum() - np.trace(ctx["K"][v])) / (ctx["K"][v].size - len(ctx["K"][v])))
                            for v in ("raw", "processed")}},
        "rho_grid_planned": fease.RHOS, "rho_grid_used": rhos,
        "scale_correction": {"rule": "extend the grid once by RHO_EXTENSION if a selected rho is the largest planned value",
                             "applied": extended, "extension": fease.RHO_EXTENSION if extended else []},
        "criteria": CRITERIA, "criteria_note": "Gate 3 thresholds, unchanged; reference is item-CF on the same split",
        "selection_split": f"Validation A (odd question ids), n={int(rows.sum())}",
        "primary_rule": "rho > 0 with overall NDCG@10 >= item-CF - delta; highest tail NDCG@10; ties -> overall -> smaller rho",
        "secondary_rule": "rho > 0 with the highest overall NDCG@10; ties -> HR@10 -> MRR -> smaller rho",
        "common_selected_on": "RAW variant",
        "primary_common": prim, "secondary_common": sec,
        "separately_tuned_processed": {"primary": rec(sel["processed"]["primary"]), "secondary": rec(sel["processed"]["secondary"])},
        "reference_on_A": {"item_cf": ref, "ease": {k: float(ease_a[k]) for k in ("NDCG@10", "NDCG@10_tail", "HR@10", "Coverage@10")}},
        "tie_break": "WineID ascending (PROVISIONAL, pending P4)", "k": 10,
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED}, "inputs": l2c.input_hashes(),
    }
    g1.write_json(cfg, CONFIG)
    digest = sha256_bytes(CONFIG)
    CONFIG_SHA.write_text(f"{digest}  candidate_config.json\n", encoding="utf-8", newline="\n")
    g1.write_json({"tuning_seconds": time.perf_counter() - t0, "settings": int(len(tab))}, RES / "stage_a_timings.json")
    pd.set_option("display.width", 250)
    print("item-CF on A:", {k: round(v, 4) for k, v in ref.items()})
    print(tab[["variant", "rho", "eta", "HR@10", "NDCG@10", "NDCG@10_head", "NDCG@10_tail", "HR@10_tail", "Coverage@10", "TailShare@10",
               "feasible", "meets_tail_target"]].to_string(index=False, float_format="%.4f"))
    print("primary (raw):", prim, "\nsecondary (raw):", sec, "\nprocessed own:", cfg["separately_tuned_processed"],
          "\ngrid extended:", extended, "| scale:", cfg["scale_values"])
    print("config frozen, sha256 =", digest)


# ----------------------------------------------------------------------------- Stage B
def load_frozen_config():
    digest = sha256_bytes(CONFIG)
    if CONFIG_SHA.read_text(encoding="utf-8").split()[0] != digest:
        raise RuntimeError("results/P3_L2D/candidate_config.json does not match its frozen SHA256; rerun Stage A")
    return json.loads(CONFIG.read_text(encoding="utf-8")), digest


def build_models(ctx, cfg):
    g1cfg, _ = g1.load_frozen_config()
    M = {}
    keep = {"B0_MostPop": "", "B1_ItemCF": "", "Content_Raw": "raw", "Content_Processed": "processed",
            "M0_Hybrid_Raw": "raw", "M1_Hybrid_Processed": "processed"}
    for name, (S, _, desc) in g1.build_models(ctx, g1cfg).items():
        if name in keep:
            M[name] = dict(S=S, variant=keep[name], group="reference", setting=desc, rho=None)
    Bm, S = model(ctx, "raw", 0.0)
    M["EASE"] = dict(S=S, variant="", group="reference", setting=f"lambda={fease.LAMBDA}", rho=0.0, B=Bm)
    plan = [("FE_EASE", cfg["primary_common"], "strict_controlled_primary", "Gate 3 rule"),
            ("FE_EASEmax", cfg["secondary_common"], "strict_controlled_secondary", "max overall NDCG@10")]
    used = set()
    for prefix, c, group, why in plan:
        if c is None or c["rho"] in used:
            continue
        used.add(c["rho"])
        for v in ("raw", "processed"):
            Bm, S = model(ctx, v, c["rho"])
            M[f"{prefix}_{v.capitalize()}"] = dict(S=S, variant=v, group=group, rho=c["rho"], B=Bm,
                                                   setting=f"rho={c['rho']:g}, lambda={fease.LAMBDA} (common, from raw; {why})")
    for tag, key in (("sep", "primary"), ("maxsep", "secondary")):
        c = cfg["separately_tuned_processed"][key]
        if c is not None and c["rho"] not in used:
            used.add(c["rho"])
            Bm, S = model(ctx, "processed", c["rho"])
            M[f"FE_EASE{tag}_Processed"] = dict(S=S, variant="processed", group="separately_tuned", rho=c["rho"], B=Bm,
                                                setting=f"rho={c['rho']:g}, lambda={fease.LAMBDA} (processed's own, {key} rule)")
    return M


def stage_b(ctx, write_rankings=False):
    cfg, digest = load_frozen_config()
    if cfg["inputs"] != l2c.input_hashes():
        raise RuntimeError("inputs changed since the L2-D config was frozen")
    b, delta, eps = ctx["bundle"], CRITERIA["delta_overall_ndcg"], CRITERIA["epsilon_tail_ndcg"]
    ans = evaluate.load_val_answer_cols(b)
    all_rows = np.ones(b.n, dtype=bool)
    splits = {"A": b.half == "A", "B": b.half == "B", "all": all_rows}
    slices = evaluate.slice_masks(b, ans)
    tail_ans = b.is_tail[ans]
    models = build_models(ctx, cfg)
    ranks, orders, pq = {}, {}, {}
    for name, m in models.items():
        if not np.isfinite(m["S"]).all():
            raise FloatingPointError(f"non-finite score in {name}")
        ranks[name] = evaluate.ranks_from_scores(m["S"], b.valid, ans, all_rows)
        orders[name] = hybrid.order_matrix(m["S"], b.valid)
        pq[name] = evaluate.per_question(ranks[name])
        assert np.array_equal((b.items[orders[name][0]] == b.items[ans][:, None]).argmax(axis=1) + 1, ranks[name]), name

    main, sl = [], []
    for name, m in models.items():
        for sp, rows in splits.items():
            tail = rows & slices["tail items"]
            main.append({"model": name, "variant": m["variant"], "group": m["group"], "setting": m["setting"], "split": sp,
                         "n": int(rows.sum()), **evaluate.summarize(ranks[name][rows]),
                         "NDCG@10_head": evaluate.summarize(ranks[name][rows & slices["head items"]])["NDCG@10"],
                         "NDCG@10_tail": evaluate.summarize(ranks[name][tail])["NDCG@10"],
                         "HR@10_tail": evaluate.summarize(ranks[name][tail])["HR@10"], "tail_hits": int((ranks[name][tail] <= 10).sum()),
                         **evaluate.topk_stats(orders[name][0], b, rows)})
            for sname, smask in slices.items():
                sel = rows & smask
                sl.append({"model": name, "group": m["group"], "split": sp, "slice": sname, "n": int(sel.sum()),
                           **evaluate.summarize(ranks[name][sel])})
    main, sl = pd.DataFrame(main), pd.DataFrame(sl)
    write_csv(main, "model_comparison.csv")
    write_csv(sl, "slice_results.csv")
    old = pd.read_csv(ROOT / "results" / "P3_L2C" / "model_comparison.csv").set_index(["model", "split"])
    reg = max(abs(r[m] - old.loc[(r["model"], r["split"]), m]) for _, r in main[main.group == "reference"].iterrows()
              if (r["model"], r["split"]) in old.index for m in METRICS)
    assert reg < 1e-6, f"reference models differ from Gate 4 (max abs diff {reg})"

    write_csv(pd.concat([pd.DataFrame({
        "model": name, "question_id": b.qids, "half": b.half, "answer_pop_group": np.where(tail_ans, "tail", "head"),
        "history_len": b.hlen, "ground_truth_rank": ranks[name], "HR@10": pq[name]["HR@10"].astype(int),
        "NDCG@10": pq[name]["NDCG@10"], "MRR": pq[name]["MRR"]}) for name in models], ignore_index=True),
        "per_question_metrics.csv.gz", gz=True)
    write_csv(pd.DataFrame([{"model": name, "question_id": q, "top10_wine_ids": " ".join(map(str, b.items[orders[name][0][i, :10]])),
                             "ground_truth_rank": int(ranks[name][i])} for name in models for i, q in enumerate(b.qids)]),
              "validation_top10.csv.gz", gz=True)

    fe = [n for n in models if n.startswith("FE_EASE")]
    pairs = []
    for n in fe:
        pairs += [(n, "B1_ItemCF", "feature-enhanced EASE vs item-CF (reference for the Gate 3 criteria)"),
                  (n, "EASE", "feature-enhanced EASE vs plain EASE (rho = 0)"),
                  (n, "M1_Hybrid_Processed", "feature-enhanced EASE vs Gate 1 fixed hybrid")]
    for prefix in ("FE_EASE", "FE_EASEmax"):
        if f"{prefix}_Processed" in models:
            pairs.append((f"{prefix}_Processed", f"{prefix}_Raw", "STRICT CONTROLLED raw vs processed: same rho, lambda and scale rule"))
    for n in fe:
        if "sep" in n:
            pairs.append((n, "FE_EASE_Raw" if "FE_EASE_Raw" in models else "EASE", "NOT controlled: processed uses its own rho"))
    pairs += [("EASE", "B1_ItemCF", "reference"), ("Content_Processed", "Content_Raw", "reference (Gate 1)")]
    boot = []
    for x, y, note in pairs:
        for sp in ("B", "A"):
            for sname in slices if sp == "B" else ("overall", "head items", "tail items"):
                sel = splits[sp] & slices[sname]
                for metric in METRICS:
                    r = evaluate.paired_bootstrap(pq[x][metric][sel], pq[y][metric][sel], N_BOOT, SEED)
                    boot.append({"comparison": f"{x} - {y}", "note": note, "split": sp, "slice": sname, "metric": metric, **r,
                                 "p_boot": l2c.boot_p(r)})
    g1.write_json({"method": "paired bootstrap over questions, percentile 95% CI", "n_boot": N_BOOT, "seed": SEED, "iteration": ITERATION,
                   "caution": "Uncorrected for multiple comparisons; both validation halves have been used repeatedly. "
                              "A CI that contains 0 is not evidence of no loss.", "results": boot}, RES / "bootstrap_results.json")
    bd = pd.DataFrame(boot).set_index(["comparison", "split", "slice", "metric"])

    acc = []
    for n in fe + ["EASE"]:
        c = f"{n} - B1_ItemCF"
        o, t, h = (bd.loc[(c, "B", s, "NDCG@10")] for s in ("overall", "tail items", "head items"))
        row = {"model": n, "setting": models[n]["setting"],
               "overall_diff": o["diff"], "overall_ci_low": o["ci95_low"], "overall_ci_high": o["ci95_high"],
               "non_inferior_overall (ci_low > -delta)": bool(o["ci95_low"] > -delta),
               "overall_gain_ci_excludes_0": bool(o["ci95_low"] > 0),
               "tail_diff": t["diff"], "tail_ci_low": t["ci95_low"], "tail_ci_high": t["ci95_high"],
               "tail_target_met_point (diff >= epsilon)": bool(t["diff"] >= eps), "tail_gain_ci_excludes_0": bool(t["ci95_low"] > 0),
               "head_diff": h["diff"], "head_ci_low": h["ci95_low"], "head_ci_high": h["ci95_high"],
               "both_overall_and_tail_improve_point": bool(o["diff"] > 0 and t["diff"] > 0)}
        if n != "EASE":
            e = bd.loc[(f"{n} - EASE", "B", "overall", "NDCG@10")]
            et = bd.loc[(f"{n} - EASE", "B", "tail items", "NDCG@10")]
            row.update({"vs_ease_overall_diff": e["diff"], "vs_ease_ci_low": e["ci95_low"], "vs_ease_ci_high": e["ci95_high"],
                        "vs_ease_tail_diff": et["diff"], "vs_ease_tail_ci_low": et["ci95_low"], "vs_ease_tail_ci_high": et["ci95_high"]})
        acc.append(row)
    acc = pd.DataFrame(acc)
    write_csv(acc, "acceptance_check_B.csv")

    tb, refb = grid(ctx, ans, splits["B"], "B (post-freeze, not used for selection)", cfg["rho_grid_used"])
    tb["overall_diff_vs_itemcf"] = tb["NDCG@10"] - refb["NDCG@10"]
    tb["tail_diff_vs_itemcf"] = tb["NDCG@10_tail"] - refb["NDCG@10_tail"]
    write_csv(tb, "tradeoff_B_postfreeze.csv")

    lat = {}
    for name in ["EASE"] + [n for n in ("FE_EASE_Processed", "FE_EASEmax_Processed") if n in models]:
        o, nv = orders[name]
        t_all = np.empty(b.n)
        for i in range(b.n):
            v = b.valid[i]
            cand, c, h = b.items[v], b.item_rows[v], b.hist_rows[i]
            t = time.perf_counter()
            ranked = cand[hybrid.rank_order(ease.ease_scores(models[name]["B"], h, c), cand)]
            t_all[i] = time.perf_counter() - t
            assert np.array_equal(ranked, b.items[o[i, :nv[i]]]), f"{name}: single-question and batch rankings differ"
        lat[name] = {"latency_ms_mean": float(t_all.mean() * 1e3), "latency_ms_p95": float(np.percentile(t_all, 95) * 1e3)}
    rank_files = {}
    if write_rankings:
        for name in models:
            path = RES / "rankings" / f"validation_rankings_{name}.jsonl.gz"
            predict.write_rankings(path, b, orders[name][0], orders[name][1], name)
            rank_files[name] = sha256_bytes(path)
    ta = json.loads((RES / "stage_a_timings.json").read_text(encoding="utf-8"))
    g1.write_json({
        "note": "Wall time, one machine, CPU only. Compared with EASE the only extra offline work is X X^T (1,007 x 1,007).",
        "feature_preprocessing_seconds": {"p2_features_load": ctx["T"]["feature_load_seconds"], "feature_gram_XXt": ctx["T4"]["feature_gram_seconds"]},
        "model_build_seconds": {"gram_RtR": ctx["T4"]["gram_RtR_seconds"], "cholesky_solve_per_setting": ctx["fit_seconds"]},
        "training_seconds": 0, "search_validation_A": ta, "online_inference_single_question": lat,
        "money_usd": 0, "llm_tokens": 0, "gpu": "none", "environment": g1.environment()}, RES / "cost_log.json")
    det = ["candidate_config.json", "tuning_validation_A.csv", "model_comparison.csv", "slice_results.csv", "bootstrap_results.json",
           "acceptance_check_B.csv", "tradeoff_B_postfreeze.csv", "per_question_metrics.csv.gz", "validation_top10.csv.gz"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    g1.write_json({
        "experiment": "P3 L2-D feature-enhanced EASE, validation only (Gate 5). Last model experiment.", "iteration": ITERATION,
        "base_commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "earlier_gates": {"gate1": "dbce92d", "gate2": "431d361", "gate3": "a64a0cf", "gate4": "af63f6d"},
        "commands": ["python model/p3/run_l2d.py --stage all", "python -m pytest model/p3/tests -q"],
        "full_rankings": "not written by default; `python model/p3/run_l2d.py --stage B --write-rankings`",
        "full_rankings_sha256": rank_files, "answers_of_test_split_read": False, "test_evaluation_run": False,
        "frozen_config_sha256": digest, "criteria": CRITERIA, "reference_regression_max_abs_diff_vs_gate4": float(reg),
        "seed": SEED, "n_boot": N_BOOT, "inputs": l2c.input_hashes(),
        "deterministic_outputs_sha256": {n: sha256_bytes(RES / n) for n in det},
        "models": {n: {k: m[k] for k in ("variant", "group", "setting", "rho")} for n, m in models.items()},
        "environment": g1.environment()}, RES / "experiment_manifest.json")

    pd.set_option("display.width", 250)
    cols = ["model", "group", "setting", "HR@10", "NDCG@10", "NDCG@10_head", "NDCG@10_tail", "HR@10_tail", "tail_hits", "Coverage@10", "TailShare@10"]
    print("\nValidation B (n=%d)\n" % splits["B"].sum(), main[main.split == "B"][cols].to_string(index=False, float_format="%.4f"))
    print("\nacceptance (vs item-CF; delta=%.3f, epsilon=%.3f)\n" % (delta, eps), acc.drop(columns=["setting"]).to_string(index=False, float_format="%.4f"))
    q = bd.reset_index()
    q = q[(q.metric == "NDCG@10") & q.slice.isin(["overall", "head items", "tail items"])]
    print(q[["comparison", "split", "slice", "diff", "ci95_low", "ci95_high"]].to_string(index=False, float_format="%.4f"))
    print(tb[["variant", "rho", "NDCG@10", "NDCG@10_head", "NDCG@10_tail", "Coverage@10", "overall_diff_vs_itemcf", "tail_diff_vs_itemcf"]]
          .to_string(index=False, float_format="%.4f"))
    print("latency:", lat, "| fit s:", {k: round(v, 3) for k, v in ctx["fit_seconds"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "all"], default="all")
    ap.add_argument("--write-rankings", action="store_true")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    ctx = prepare()
    if args.stage in ("A", "all"):
        stage_a(ctx)
    if args.stage in ("B", "all"):
        stage_b(ctx, args.write_rankings)


if __name__ == "__main__":
    main()

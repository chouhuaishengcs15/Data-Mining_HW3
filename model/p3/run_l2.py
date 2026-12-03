"""P3 L2-A: multi-representation benchmark (exploratory iteration, validation only).

Same P1 history, validation questions, candidate masks, ranking rule and evaluator as Gate 1.
    A  feature-based + collaborative:  Gate 1 models (rebuilt from the frozen Gate 1 config) + EASE
    B  knowledge graph:                Personalized PageRank on a raw and on P2's processed graph
    C  text:                           frozen e5-small-v2 embeddings of raw and processed wine cards
    optional fusion screening:         KG / text score replaces the content branch of the Gate 1 hybrid

Stage A (Validation A = odd question ids only)
    EASE lambda, KG damping (one common value for both graphs + separately tuned),
    fusion weights for the screening; then FREEZE results/P3_L2/candidate_config.json (+ .sha256).
Stage B (after the freeze)
    every model on Validation A / B / all, slices, paired bootstrap, costs. Nothing computed
    here changes the config. Validation B was already used by P2 and by Gate 1: these numbers
    are exploratory, not independent test evidence.

Usage (repo root):
    python model/p3/textcards.py && python model/p3/text_encode.py     # once; text_encode needs torch
    python model/p3/run_l2.py --stage all
    python model/p3/run_l2.py --stage B --write-rankings               # also full rankings (large, not committed)

Gate 1 outputs in results/P3/ are only read.
"""
import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

import collaborative
import content
import ease
import evaluate
import hybrid
import kg
import predict
import run_validation as g1
import textcards
import tune
from p3data import DATASET, ROOT, load_history, sha256_bytes, sha256_lf

RES = ROOT / "results" / "P3_L2"
CONFIG = RES / "candidate_config.json"
CONFIG_SHA = RES / "candidate_config.sha256"
SEED, N_BOOT = 0, 2000
METRICS = ("NDCG@10", "HR@10", "MRR")
REPS = ("kg", "text")
ITERATION = "L2-A (exploratory; Validation B was already used by P2 and by Gate 1)"


def write_csv(df, name, gz=False):
    import gzip
    path = RES / name
    text = df.to_csv(index=False, lineterminator="\n", float_format="%.6f")
    if gz:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            f.write(text.encode("utf-8"))
    else:
        path.write_text(text, encoding="utf-8", newline="\n")
    return path


def score_matrix(bundle, kernel, M):
    """[questions, catalog] scores, built question by question with the single-request kernel."""
    out = np.zeros(bundle.valid.shape)
    for i in range(bundle.n):
        v = bundle.valid[i]
        out[i, v] = kernel(M, bundle.hist_rows[i], bundle.item_rows[v])
    return out


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t


# ----------------------------------------------------------------------------- offline build
def prepare():
    """Gate 1 context + EASE (all lambdas), KG-PPR (2 graphs x all dampings), text embeddings."""
    ctx = g1.prepare()
    b, T = ctx["bundle"], {}
    R, _ = collaborative.build_interactions(load_history(), b.all_ids)
    G, T["ease_gram_seconds"] = timed(ease.gram, R)
    ctx["ease_B"], ctx["ease_S"], T["ease_fit_seconds"] = {}, {}, {}
    for lam in ease.LAMBDAS:
        ctx["ease_B"][lam], T["ease_fit_seconds"][str(lam)] = timed(ease.fit, G, lam)
        ctx["ease_S"][lam] = score_matrix(b, ease.ease_scores, ctx["ease_B"][lam])

    ctx["graph"], ctx["kg_W"], ctx["kg_S"], ctx["kg_solver"] = {}, {}, {}, {}
    T["kg_graph_build_seconds"], T["kg_ppr_seconds"] = {}, {}
    for v in ("raw", "processed"):
        ctx["graph"][v], T["kg_graph_build_seconds"][v] = timed(lambda v=v: kg.Graph(kg.load_triples(v), b.all_ids))
        for d in kg.DAMPINGS:
            (W, info), sec = timed(kg.wine_ppr_matrix, ctx["graph"][v], d)
            ctx["kg_W"][v, d], ctx["kg_solver"][v, d] = W, info
            T["kg_ppr_seconds"][f"{v}_{d}"] = sec
            ctx["kg_S"][v, d] = score_matrix(b, kg.kg_scores, W)

    ctx["text_X"], ctx["text_S"], T["text_load_seconds"] = {}, {}, {}
    for v in ("raw", "processed"):
        ctx["text_X"][v], T["text_load_seconds"][v] = timed(textcards.load_embeddings, v, b.all_ids)
        ctx["text_S"][v] = score_matrix(b, content.content_scores, ctx["text_X"][v])
    for name, m in [*[(f"EASE {k}", m) for k, m in ctx["ease_S"].items()], *[(f"KG {k}", m) for k, m in ctx["kg_S"].items()],
                    *[(f"text {k}", m) for k, m in ctx["text_S"].items()]]:
        if not np.isfinite(m).all():
            raise FloatingPointError(f"non-finite scores in {name}")
    ctx["T2"] = T
    return ctx


def input_hashes():
    out = g1.input_hashes()
    out["EDA/processed/kg_triples.tsv"] = {"sha256_lf": sha256_lf(kg.KG_FILE)}
    out["EDA/processed/wines_normalized.csv"] = {"sha256_lf": sha256_lf(ROOT / "EDA" / "processed" / "wines_normalized.csv")}
    meta = textcards.load_meta()
    for v in textcards.VARIANTS:
        out[f"results/P3_L2/text/cards_{v}.jsonl"] = {"sha256": meta["variants"][v]["cards_sha256"]}
        out[f"results/P3_L2/text/embeddings_{v}.npy"] = {"sha256_bytes": sha256_bytes(textcards.TEXT_DIR / f"embeddings_{v}.npy")}
    out["results/P3/candidate_config.json (Gate 1, frozen)"] = {"sha256_bytes": sha256_bytes(g1.CONFIG)}
    return out


def best_row(df, param):
    """NDCG@10 -> HR@10 -> MRR (rounded to 12 dp) -> smallest parameter value."""
    d = df.copy()
    for m in METRICS:
        d[m + "_r"] = d[m].round(12)
    return d.sort_values([m + "_r" for m in METRICS] + [param], ascending=[False] * 3 + [True], kind="stable").iloc[0]


def norm_branch(ctx, rep, variant, damping):
    """Min-max normalized KG / text score that replaces the content branch in the screening."""
    S = ctx["kg_S"][variant, damping] if rep == "kg" else ctx["text_S"][variant]
    return hybrid.minmax_rows(S, ctx["bundle"].valid)


# ----------------------------------------------------------------------------- Stage A
def stage_a(ctx):
    b, norm = ctx["bundle"], ctx["norm"]
    ans_a = evaluate.load_val_answer_cols(b, half="A")       # Validation B answers stay hidden
    rows_a = b.half == "A"
    ev = lambda S: evaluate.summarize(evaluate.ranks_from_scores(S, b.valid, ans_a, rows_a))  # noqa: E731
    t0 = time.perf_counter()
    tun = []
    for lam in ease.LAMBDAS:
        tun.append({"family": "EASE", "variant": "", "parameter": "lambda", "value": lam, **ev(ctx["ease_S"][lam])})
    for v in ("raw", "processed"):
        for d in kg.DAMPINGS:
            tun.append({"family": "KG-PPR", "variant": v, "parameter": "damping", "value": d, **ev(ctx["kg_S"][v, d]),
                        "ppr_iterations": ctx["kg_solver"][v, d]["iterations"]})
        tun.append({"family": "Text", "variant": v, "parameter": "(none)", "value": np.nan, **ev(ctx["text_S"][v])})
    tun = pd.DataFrame(tun)
    tun.insert(0, "split", "A")
    write_csv(tun, "tuning_validation_A.csv")

    e = tun[tun.family == "EASE"]
    lam = int(best_row(e, "value")["value"])
    k = tun[tun.family == "KG-PPR"]
    k_mean = k.groupby("value", as_index=False)[list(METRICS)].mean()
    d_common = float(best_row(k_mean, "value")["value"])
    d_sep = {v: float(best_row(k[k.variant == v], "value")["value"]) for v in ("raw", "processed")}

    # fusion screening: 66-grid on A with the KG / text score in the content slot (exploratory)
    grids, fusion = [], {}
    for rep in REPS:
        per = {}
        for v in ("raw", "processed"):
            g = tune.grid_search(norm_branch(ctx, rep, v, d_common), norm["F"], norm["P"], b.valid, ans_a, rows_a)
            g.insert(0, "representation", rep)
            g.insert(1, "variant", v)
            g.insert(2, "split", "A")
            grids.append(g)
            per[v] = g
        mean = per["raw"].copy()
        for m in METRICS:
            mean[m] = (per["raw"][m].to_numpy() + per["processed"][m].to_numpy()) / 2
        fusion[rep] = {"common_on_A": tune.select(mean, min_a=1),
                       "separately_tuned": {v: tune.select(per[v]) for v in per}}
    write_csv(pd.concat(grids, ignore_index=True), "fusion_grid_search_A.csv")
    seconds = time.perf_counter() - t0

    g1cfg, g1sha = g1.load_frozen_config()
    meta = textcards.load_meta()
    cfg = {
        "name": "P3 L2-A multi-representation benchmark", "iteration": ITERATION,
        "selection_split": f"Validation A (odd question ids), n={int(rows_a.sum())}",
        "selection_rule": "maximize NDCG@10 on Validation A; ties -> HR@10 -> MRR -> smallest parameter value",
        "tie_break": "WineID ascending (PROVISIONAL, pending P4)", "k": 10,
        "gate1": {"config_sha256": g1sha, "strict_common_weights": g1cfg["strict_common_weights"]["int"],
                  "note": "Gate 1 models are rebuilt from the frozen Gate 1 config, not re-tuned"},
        "ease": {**ease.PARAMS, "lambda_grid": ease.LAMBDAS, "lambda": lam,
                 "A_metrics": {m: float(e[e.value == lam][m].iloc[0]) for m in METRICS}},
        "kg_ppr": {**kg.PARAMS, "damping_grid": kg.DAMPINGS,
                   "strict_common_damping": d_common,
                   "strict_common_rule": "one damping for both graphs: highest MEAN of the raw-graph and "
                                         "processed-graph NDCG@10 on Validation A",
                   "separately_tuned_damping": d_sep,
                   "raw_graph": "wine-attribute edges from P1 wines.csv columns as they are",
                   "processed_graph": "P2 EDA/processed/kg_triples.tsv, undirected"},
        "text": {k: meta[k] for k in ("model", "revision", "prefix", "max_length", "pooling", "normalization",
                                      "truncation", "fine_tuning")} |
                {"hyperparameters_tuned": "none", "user_profile": "uniform mean of liked-wine embeddings, then L2",
                 "cards": "interaction statistics and the WineID tag removed from both card sets"},
        "fusion_screening": {
            "definition": "Gate 1 hybrid with the content branch replaced by the KG-PPR (common damping) or text score; "
                          "same item-CF and popularity branches, same per-question min-max",
            "fixed_weights_from_gate1": g1cfg["strict_common_weights"]["int"],
            "common_rule": "66-grid on A, alpha >= 0.1, highest MEAN of raw and processed NDCG@10",
            **fusion},
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED},
        "inputs": input_hashes(),
    }
    g1.write_json(cfg, CONFIG)
    digest = sha256_bytes(CONFIG)
    CONFIG_SHA.write_text(f"{digest}  candidate_config.json\n", encoding="utf-8", newline="\n")
    g1.write_json({"tuning_seconds": seconds, "settings": int(len(tun) + sum(len(g) for g in grids))}, RES / "stage_a_timings.json")
    print(tun.to_string(index=False, float_format="%.4f"))
    print("EASE lambda =", lam, "| KG damping common =", d_common, "separately tuned =", d_sep)
    print("fusion:", {r: (f["common_on_A"]["int"], {v: s["int"] for v, s in f["separately_tuned"].items()}) for r, f in fusion.items()})
    print("config frozen, sha256 =", digest)


# ----------------------------------------------------------------------------- Stage B
def load_frozen_config():
    digest = sha256_bytes(CONFIG)
    if CONFIG_SHA.read_text(encoding="utf-8").split()[0] != digest:
        raise RuntimeError("results/P3_L2/candidate_config.json does not match its frozen SHA256; rerun Stage A")
    return json.loads(CONFIG.read_text(encoding="utf-8")), digest


def build_models(ctx, cfg):
    """name -> dict(S, family, representation, variant, group, setting)."""
    g1cfg, _ = g1.load_frozen_config()
    norm = ctx["norm"]
    M = {}
    info = {"B0_MostPop": ("Popularity", "interactions", ""), "B1_ItemCF": ("Item-CF", "interactions", ""),
            "Content_Raw": ("Feature content", "feature", "raw"), "Content_Processed": ("Feature content", "feature", "processed"),
            "B2_ContentPop_Raw": ("Feature content + pop", "feature", "raw"),
            "B2_ContentPop_Processed": ("Feature content + pop", "feature", "processed"),
            "M0_Hybrid_Raw": ("Fixed hybrid (feature)", "feature", "raw"),
            "M1_Hybrid_Processed": ("Fixed hybrid (feature)", "feature", "processed")}
    for name, (S, group, desc) in g1.build_models(ctx, g1cfg).items():
        if name in info:
            fam, rep, var = info[name]
            M[name] = dict(S=S, family=fam, representation=rep, variant=var, group="gate1_" + group, setting=desc)
    lam = cfg["ease"]["lambda"]
    M["EASE"] = dict(S=ctx["ease_S"][lam], family="EASE", representation="interactions", variant="",
                     group="l2_standalone", setting=f"lambda={lam}")
    dc, ds = cfg["kg_ppr"]["strict_common_damping"], cfg["kg_ppr"]["separately_tuned_damping"]
    for v in ("raw", "processed"):
        V = v.capitalize()
        M[f"KGPPR_{V}"] = dict(S=ctx["kg_S"][v, dc], family="KG-PPR", representation="kg", variant=v,
                               group="l2_strict_controlled", setting=f"damping={dc} (common)")
        M[f"Text_{V}"] = dict(S=ctx["text_S"][v], family="Text embedding", representation="text", variant=v,
                              group="l2_strict_controlled", setting="e5-small-v2, frozen, no hyperparameter")
    for v in ("raw", "processed"):
        M[f"KGPPRsep_{v.capitalize()}"] = dict(S=ctx["kg_S"][v, ds[v]], family="KG-PPR", representation="kg", variant=v,
                                               group="l2_separately_tuned", setting=f"damping={ds[v]}")
    fs = cfg["fusion_screening"]
    wtxt = lambda w: "alpha/beta/gamma=" + "/".join(f"{x / 10:.1f}" for x in w)  # noqa: E731
    label = {"kg": "KG", "text": "Text"}
    for rep in REPS:
        for v in ("raw", "processed"):
            cn = norm_branch(ctx, rep, v, dc)
            V = v.capitalize()
            fam = f"Fixed hybrid ({label[rep]} in content slot)"
            for tag, w, group in (("", tuple(fs["fixed_weights_from_gate1"]), "l2_fusion_fixed_gate1_weights"),
                                  ("c", tuple(fs[rep]["common_on_A"]["int"]), "l2_fusion_common_weights_A"),
                                  ("sep", tuple(fs[rep]["separately_tuned"][v]["int"]), "l2_fusion_separately_tuned")):
                M[f"Hyb{label[rep]}{tag}_{V}"] = dict(S=hybrid.fuse(cn, norm["F"], norm["P"], w), family=fam,
                                                      representation=rep, variant=v, group=group, setting=wtxt(w))
    return M


def latency(ctx, cfg, orders):
    """Per-request cost of each standalone scorer (score ~900 candidates + full sort), single-question path."""
    b = ctx["bundle"]
    lp = np.zeros(len(b.all_ids))
    lp[b.item_rows] = hybrid.log_popularity(b.likes)
    w = tuple(cfg["gate1"]["strict_common_weights"])
    dc = cfg["kg_ppr"]["strict_common_damping"]
    Xp, S = ctx["feats"]["processed"], ctx["S"]

    def hyb(h, c):
        return hybrid.fuse(hybrid.minmax(content.content_scores(Xp, h, c)), hybrid.minmax(collaborative.cf_scores(S, h, c)),
                           hybrid.minmax(lp[c]), w)
    scorers = {
        "B0_MostPop": lambda h, c: lp[c],
        "B1_ItemCF": lambda h, c: collaborative.cf_scores(S, h, c),
        "EASE": lambda h, c: ease.ease_scores(ctx["ease_B"][cfg["ease"]["lambda"]], h, c),
        "Content_Processed": lambda h, c: content.content_scores(Xp, h, c),
        "KGPPR_Processed": lambda h, c: kg.kg_scores(ctx["kg_W"]["processed", dc], h, c),
        "Text_Processed": lambda h, c: content.content_scores(ctx["text_X"]["processed"], h, c),
        "M1_Hybrid_Processed": hyb,
    }
    out = {}
    for name, fn in scorers.items():
        lat = np.empty(b.n)
        o, nv = orders[name]
        for i in range(b.n):
            v = b.valid[i]
            cand, c, h = b.items[v], b.item_rows[v], b.hist_rows[i]
            t = time.perf_counter()
            s = fn(h, c)
            ranked = cand[hybrid.rank_order(s, cand)]
            lat[i] = time.perf_counter() - t
            assert np.array_equal(ranked, b.items[o[i, :nv[i]]]), f"{name}: single-question and batch rankings differ"
        out[name] = {"latency_ms_mean": float(lat.mean() * 1e3), "latency_ms_p50": float(np.percentile(lat, 50) * 1e3),
                     "latency_ms_p95": float(np.percentile(lat, 95) * 1e3), "latency_ms_max": float(lat.max() * 1e3)}
    return out


def stage_b(ctx, write_rankings=False):
    cfg, digest = load_frozen_config()
    if cfg["inputs"] != input_hashes():
        raise RuntimeError("inputs changed since the L2 config was frozen")
    b, T, T2 = ctx["bundle"], ctx["T"], ctx["T2"]
    ans = evaluate.load_val_answer_cols(b)
    all_rows = np.ones(b.n, dtype=bool)
    splits = {"A": b.half == "A", "B": b.half == "B", "all": all_rows}
    slices = evaluate.slice_masks(b, ans)
    models = build_models(ctx, cfg)

    ranks, orders, pq = {}, {}, {}
    for name, m in models.items():
        ranks[name] = evaluate.ranks_from_scores(m["S"], b.valid, ans, all_rows)
        orders[name] = hybrid.order_matrix(m["S"], b.valid)
        pq[name] = evaluate.per_question(ranks[name])
        pos = (b.items[orders[name][0]] == b.items[ans][:, None]).argmax(axis=1) + 1
        assert np.array_equal(pos, ranks[name]), name

    lat = latency(ctx, cfg, orders)
    meta = textcards.load_meta()
    lam, dc = cfg["ease"]["lambda"], cfg["kg_ppr"]["strict_common_damping"]
    offline = {  # seconds to build what the scorer needs, from the P1 / P2 files
        "Popularity": 0.0, "Item-CF": T["cf_matrix_build_seconds"],
        "EASE": T2["ease_gram_seconds"] + T2["ease_fit_seconds"][str(lam)],
        "Feature content": {"raw": T["feature_load_seconds"]["raw"], "processed": T["feature_load_seconds"]["processed"]},
        "KG-PPR": {v: T2["kg_graph_build_seconds"][v] + T2["kg_ppr_seconds"][f"{v}_{dc}"] for v in ("raw", "processed")},
        "Text embedding": {v: meta["variants"][v]["encode_seconds"] for v in ("raw", "processed")},
    }
    lat_of = {"Popularity": "B0_MostPop", "Item-CF": "B1_ItemCF", "EASE": "EASE", "Feature content": "Content_Processed",
              "KG-PPR": "KGPPR_Processed", "Text embedding": "Text_Processed", "Fixed hybrid (feature)": "M1_Hybrid_Processed"}

    main, sl = [], []
    for name, m in models.items():
        off = offline.get(m["family"])
        off = off.get(m["variant"]) if isinstance(off, dict) else off
        lt = lat.get(lat_of.get(m["family"], ""), {})
        for sp, rows in splits.items():
            tail = rows & slices["tail items"]
            main.append({"model": name, "family": m["family"], "representation": m["representation"], "variant": m["variant"],
                         "group": m["group"], "setting": m["setting"], "split": sp, "n": int(rows.sum()),
                         **evaluate.summarize(ranks[name][rows]),
                         "NDCG@10_head": evaluate.summarize(ranks[name][rows & slices["head items"]])["NDCG@10"],
                         "NDCG@10_tail": evaluate.summarize(ranks[name][tail])["NDCG@10"],
                         "HR@10_tail": evaluate.summarize(ranks[name][tail])["HR@10"],
                         **evaluate.topk_stats(orders[name][0], b, rows),
                         "offline_build_seconds": off, "latency_ms_mean": lt.get("latency_ms_mean"),
                         "latency_ms_p95": lt.get("latency_ms_p95")})
            for sname, smask in slices.items():
                sel = rows & smask
                sl.append({"model": name, "family": m["family"], "variant": m["variant"], "group": m["group"], "split": sp,
                           "slice": sname, "n": int(sel.sum()), **evaluate.summarize(ranks[name][sel])})
    main, sl = pd.DataFrame(main), pd.DataFrame(sl)
    write_csv(main, "model_comparison.csv")
    write_csv(sl, "slice_results.csv")

    # Gate 1 models must reproduce the Gate 1 table exactly (same code path, same frozen config)
    old = pd.read_csv(ROOT / "results" / "P3" / "validation_results.csv").set_index(["model", "split"])
    reg = max(abs(r[m] - old.loc[(r["model"], r["split"]), m]) for _, r in main[main.group.str.startswith("gate1")].iterrows()
              for m in (*METRICS, "NDCG@10_tail", "Coverage@10", "TailShare@10"))
    assert reg < 1e-6, f"Gate 1 numbers not reproduced (max abs diff {reg})"

    tail_ans = b.is_tail[ans]
    per_q = pd.concat([pd.DataFrame({
        "model": name, "question_id": b.qids, "half": b.half, "answer_pop_group": np.where(tail_ans, "tail", "head"),
        "history_len": b.hlen, "ground_truth_rank": ranks[name], "HR@10": pq[name]["HR@10"].astype(int),
        "NDCG@10": pq[name]["NDCG@10"], "MRR": pq[name]["MRR"]}) for name in models], ignore_index=True)
    write_csv(per_q, "per_question_metrics.csv.gz", gz=True)
    top = pd.DataFrame([{"model": name, "question_id": q, "top10_wine_ids": " ".join(map(str, b.items[orders[name][0][i, :10]])),
                         "ground_truth_rank": int(ranks[name][i])} for name in models for i, q in enumerate(b.qids)])
    write_csv(top, "validation_top10.csv.gz", gz=True)

    # ---- predefined comparisons (all of them are saved, whatever the sign)
    STRICT = "STRICT CONTROLLED raw vs processed: same algorithm and hyperparameters, only the data representation differs"
    rp = [("Content_Processed", "Content_Raw", "Feature content", STRICT),
          ("M1_Hybrid_Processed", "M0_Hybrid_Raw", "Fixed hybrid (feature)", STRICT),
          ("KGPPR_Processed", "KGPPR_Raw", "KG-PPR", STRICT),
          ("Text_Processed", "Text_Raw", "Text embedding", STRICT),
          ("HybKG_Processed", "HybKG_Raw", "Fixed hybrid (KG in content slot), Gate 1 weights", STRICT),
          ("HybText_Processed", "HybText_Raw", "Fixed hybrid (Text in content slot), Gate 1 weights", STRICT),
          ("HybKGc_Processed", "HybKGc_Raw", "Fixed hybrid (KG in content slot), common weights from A", STRICT),
          ("HybTextc_Processed", "HybTextc_Raw", "Fixed hybrid (Text in content slot), common weights from A", STRICT),
          ("KGPPRsep_Processed", "KGPPRsep_Raw", "KG-PPR, separately tuned damping", "NOT controlled: damping tuned per graph"),
          ("HybKGsep_Processed", "HybKGsep_Raw", "Fixed hybrid (KG), separately tuned", "NOT controlled: weights tuned per variant"),
          ("HybTextsep_Processed", "HybTextsep_Raw", "Fixed hybrid (Text), separately tuned", "NOT controlled: weights tuned per variant")]
    CROSS = "model / representation benchmark (not a single-variable data-processing experiment)"
    cross = [("EASE", "B1_ItemCF"), ("EASE", "M1_Hybrid_Processed"),
             ("KGPPR_Processed", "Content_Processed"), ("Text_Processed", "Content_Processed"),
             ("KGPPR_Processed", "Text_Processed"), ("KGPPR_Raw", "Content_Raw"), ("Text_Raw", "Content_Raw"),
             ("KGPPR_Processed", "B1_ItemCF"), ("Text_Processed", "B1_ItemCF"), ("Content_Processed", "B1_ItemCF"),
             ("HybKG_Processed", "M1_Hybrid_Processed"), ("HybText_Processed", "M1_Hybrid_Processed"),
             ("HybKG_Processed", "B1_ItemCF"), ("HybText_Processed", "B1_ItemCF"), ("M1_Hybrid_Processed", "B1_ItemCF"),
             ("HybKG_Processed", "EASE"), ("HybText_Processed", "EASE")]
    boot = []

    def add(x, y, note, sp, sname):
        sel = splits[sp] & slices[sname]
        for metric in METRICS:
            boot.append({"comparison": f"{x} - {y}", "note": note, "split": sp, "slice": sname, "metric": metric,
                         **evaluate.paired_bootstrap(pq[x][metric][sel], pq[y][metric][sel], N_BOOT, SEED)})
    for x, y, _, note in rp:
        for sname in slices:
            add(x, y, note, "B", sname)
        for sname in ("overall", "head items", "tail items"):
            add(x, y, note, "A", sname)
    for x, y in cross:
        for sname in ("overall", "head items", "tail items"):
            add(x, y, CROSS, "B", sname)
        add(x, y, CROSS, "A", "overall")
    g1.write_json({"method": "paired bootstrap over questions, percentile 95% CI", "n_boot": N_BOOT, "seed": SEED,
                   "iteration": ITERATION,
                   "caution": "Many comparisons on a validation half that has been looked at before; intervals are not "
                              "corrected for multiple comparisons. Treat them as descriptive.",
                   "results": boot}, RES / "bootstrap_results.json")
    bd = pd.DataFrame(boot).set_index(["comparison", "split", "slice", "metric"])

    rep_rows = []
    mB = main[main.split == "B"].set_index("model")
    for x, y, label, note in rp:
        c = f"{x} - {y}"
        row = {"comparison": label, "controlled": note.startswith("STRICT"), "raw_model": y, "processed_model": x,
               "setting_raw": models[y]["setting"], "setting_processed": models[x]["setting"], "n_B": int(splits["B"].sum())}
        for m in METRICS:
            r = bd.loc[(c, "B", "overall", m)]
            row.update({f"{m}_raw": mB.loc[y, m], f"{m}_processed": mB.loc[x, m], f"{m}_diff": r["diff"],
                        f"{m}_ci95_low": r["ci95_low"], f"{m}_ci95_high": r["ci95_high"]})
        for sname, key in (("head items", "head"), ("tail items", "tail")):
            r = bd.loc[(c, "B", sname, "NDCG@10")]
            row.update({f"NDCG@10_{key}_diff": r["diff"], f"NDCG@10_{key}_ci95_low": r["ci95_low"], f"NDCG@10_{key}_ci95_high": r["ci95_high"]})
        row["NDCG@10_diff_on_A"] = bd.loc[(c, "A", "overall", "NDCG@10")]["diff"]
        row["ci_excludes_0_overall_B"] = bool(row["NDCG@10_ci95_low"] > 0 or row["NDCG@10_ci95_high"] < 0)
        for k in ("Coverage@10", "TailShare@10"):
            row.update({f"{k}_raw": mB.loc[y, k], f"{k}_processed": mB.loc[x, k]})
        rep_rows.append(row)
    write_csv(pd.DataFrame(rep_rows), "representation_comparison.csv")

    # ---- every hyperparameter value on B, computed AFTER the freeze (descriptive, not used for selection)
    post = []
    for lam_ in ease.LAMBDAS:
        r = evaluate.ranks_from_scores(ctx["ease_S"][lam_], b.valid, ans, all_rows)
        post.append({"family": "EASE", "variant": "", "parameter": "lambda", "value": lam_, "selected": lam_ == lam,
                     **evaluate.summarize(r[splits["B"]]),
                     "NDCG@10_tail": evaluate.summarize(r[splits["B"] & slices["tail items"]])["NDCG@10"]})
    for d in kg.DAMPINGS:
        rr = {v: evaluate.ranks_from_scores(ctx["kg_S"][v, d], b.valid, ans, all_rows) for v in ("raw", "processed")}
        sel = splits["B"]
        diff = evaluate.paired_bootstrap(evaluate.per_question(rr["processed"][sel])["NDCG@10"],
                                         evaluate.per_question(rr["raw"][sel])["NDCG@10"], N_BOOT, SEED)
        for v in ("raw", "processed"):
            post.append({"family": "KG-PPR", "variant": v, "parameter": "damping", "value": d, "selected": d == dc,
                         **evaluate.summarize(rr[v][sel]),
                         "NDCG@10_tail": evaluate.summarize(rr[v][sel & slices["tail items"]])["NDCG@10"],
                         "processed_minus_raw_NDCG@10": diff["diff"], "ci95_low": diff["ci95_low"], "ci95_high": diff["ci95_high"]})
    post = pd.DataFrame(post)
    post.insert(0, "split", "B (post-freeze, not used for selection)")
    write_csv(post, "sensitivity_B_postfreeze.csv")

    # ---- graph statistics and one real explanation path
    gstats = {v: {**ctx["graph"][v].stats(),
                  "ppr": {str(d): ctx["kg_solver"][v, d] for d in kg.DAMPINGS},
                  "ppr_seconds": {str(d): T2["kg_ppr_seconds"][f"{v}_{d}"] for d in kg.DAMPINGS}} for v in ("raw", "processed")}
    g1.write_json(gstats, RES / "kg_stats.json")

    rank_files = {}
    if write_rankings:
        for name in models:
            path = RES / "rankings" / f"validation_rankings_{name}.jsonl.gz"
            predict.write_rankings(path, b, orders[name][0], orders[name][1], name)
            rank_files[name] = sha256_bytes(path)

    ta = json.loads((RES / "stage_a_timings.json").read_text(encoding="utf-8"))
    cost = {
        "note": "Wall time, one machine, one Python process, CPU only. Offline build and tuning are one-off; per-request "
                "cost is the latency block (score ~900 candidates and sort them, single-question code path, n=4,535).",
        "offline_build_seconds": {
            "item_cf_similarity": T["cf_matrix_build_seconds"],
            "ease": {"gram_RtR": T2["ease_gram_seconds"], "cholesky_solve_per_lambda": T2["ease_fit_seconds"],
                     "matrix": "1,007 x 1,007 float64"},
            "feature_loading": T["feature_load_seconds"],
            "kg": {"graph_build": T2["kg_graph_build_seconds"], "ppr_all_1007_seeds": T2["kg_ppr_seconds"],
                   "iterations": {f"{v}_{d}": ctx["kg_solver"][v, d]["iterations"] for v in ("raw", "processed") for d in kg.DAMPINGS}},
            "text": {"encoder": meta["model"], "revision": meta["revision"], "parameters": meta["parameters"],
                     "device": meta["device"], "model_load": meta["model_load_seconds"],
                     "encode_1007_cards": {v: meta["variants"][v]["encode_seconds"] for v in ("raw", "processed")},
                     "tokens_total": {v: meta["variants"][v]["tokens_total"] for v in ("raw", "processed")},
                     "tokens_mean": {v: meta["variants"][v]["tokens_mean"] for v in ("raw", "processed")},
                     "embedding_dim": meta["variants"]["raw"]["embedding_dim"],
                     "model_download_mb": 129, "environment": meta["environment"],
                     "load_cached_embeddings": T2["text_load_seconds"]},
        },
        "tuning_validation_A": ta,
        "inference_single_question": lat,
        "inference_note": "The text model does NOT run the encoder per request: wine embeddings are precomputed, a request is a "
                          "mean of rows and one matrix-vector product, like the feature content model.",
        "money_usd": 0, "llm_generation_tokens": 0, "gpu": "none (encoder run on CPU)",
        "environment": g1.environment(),
    }
    g1.write_json(cost, RES / "cost_log.json")

    det = ["candidate_config.json", "tuning_validation_A.csv", "fusion_grid_search_A.csv",
           "representation_comparison.csv", "slice_results.csv", "bootstrap_results.json", "sensitivity_B_postfreeze.csv",
           "per_question_metrics.csv.gz", "validation_top10.csv.gz"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    g1.write_json({
        "experiment": "P3 L2-A multi-representation benchmark, validation only (Gate 2)", "iteration": ITERATION,
        "base_commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "gate1_commit": "dbce92d",
        "commands": ["python model/p3/textcards.py", "python model/p3/text_encode.py   # needs torch + transformers",
                     "python model/p3/run_l2.py --stage all", "python model/p3/draw_pipeline_l2.py",
                     "python -m pytest model/p3/tests -q"],
        "full_rankings": "not committed and not written by default; rebuild with "
                         "`python model/p3/run_l2.py --stage B --write-rankings` -> results/P3_L2/rankings/*.jsonl.gz",
        "full_rankings_sha256": rank_files,
        "answers_of_test_split_read": False, "test_evaluation_run": False,
        "frozen_config_sha256": digest, "gate1_frozen_config_sha256": cfg["gate1"]["config_sha256"],
        "gate1_regression_max_abs_diff": float(reg), "seed": SEED, "n_boot": N_BOOT, "inputs": input_hashes(),
        "deterministic_outputs_sha256": {n: sha256_bytes(RES / n) for n in det},
        "not_byte_deterministic": "model_comparison.csv, kg_stats.json and cost_log.json contain wall-clock timings; "
                                  "their metric columns are identical across runs",
        "models": {n: {k: m[k] for k in ("family", "representation", "variant", "group", "setting")} for n, m in models.items()},
        "environment": g1.environment(),
    }, RES / "experiment_manifest.json")

    pd.set_option("display.width", 250)
    cols = ["model", "group", "HR@10", "NDCG@10", "MRR", "NDCG@10_head", "NDCG@10_tail", "HR@10_tail", "Coverage@10", "TailShare@10"]
    print("\nValidation B (n=%d)\n" % splits["B"].sum(), main[main.split == "B"][cols].to_string(index=False, float_format="%.4f"))
    rc = pd.DataFrame(rep_rows)[["comparison", "NDCG@10_raw", "NDCG@10_processed", "NDCG@10_diff", "NDCG@10_ci95_low",
                                 "NDCG@10_ci95_high", "NDCG@10_tail_diff", "NDCG@10_diff_on_A"]]
    print("\nraw vs processed (B)\n", rc.to_string(index=False, float_format="%.4f"))
    for x, y in cross:
        r = bd.loc[(f"{x} - {y}", "B", "overall", "NDCG@10")]
        print(f"{x} - {y}: {r['diff']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]")
    print("latency ms mean:", {k: round(v["latency_ms_mean"], 3) for k, v in lat.items()})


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

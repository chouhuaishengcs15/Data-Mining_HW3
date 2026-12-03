"""P3 L2-B: interaction-aware adaptive hybrid (exploratory iteration, validation only).

Hypothesis (to be tested, not assumed): giving wines with few history likes a larger weight on a
personalized knowledge score improves tail recommendation while the loss in overall accuracy
stays inside a tolerance fixed in advance.

Acceptance criteria, fixed before any number was computed (see CRITERIA):
    reference          item-CF on the same split
    delta   = 0.005    tolerated absolute loss of overall NDCG@10
    epsilon = 0.005    target absolute gain of tail NDCG@10
Selection on Validation A (identical for the adaptive and the fixed two-branch model):
    1. keep the non-degenerate settings with overall NDCG@10 >= item-CF - delta
    2. take the highest tail NDCG@10
    3. ties -> higher overall NDCG@10 -> fixed parameter order
    4. if nothing is feasible, say so; the threshold is not relaxed
The strict raw / processed pair shares the setting selected on the RAW variant.

Stage A: Validation A only -> results/P3_L2B/candidate_config.json (+ .sha256)
Stage B: after the freeze, Validation B: tables, paired bootstrap, mechanism analysis, cases.

Usage (repo root):
    python model/p3/run_l2b.py --stage all
    python model/p3/run_l2b.py --stage B --write-rankings

Gate 1 (results/P3) and Gate 2 (results/P3_L2) outputs are only read.
"""
import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

import adaptive
import collaborative
import content
import ease
import evaluate
import hybrid
import kg
import predict
import run_l2 as l2
import run_validation as g1
from p3data import ROOT, load_history, load_wines, sha256_bytes

RES = ROOT / "results" / "P3_L2B"
CONFIG = RES / "candidate_config.json"
CONFIG_SHA = RES / "candidate_config.sha256"
SEED, N_BOOT = 0, 2000
METRICS = ("NDCG@10", "HR@10", "MRR")
ITERATION = "L2-B (exploratory; Validation B was already used by P2, Gate 1 and Gate 2)"
CRITERIA = {"reference": "B1_ItemCF on the same split", "delta_overall_ndcg": 0.005, "epsilon_tail_ndcg": 0.005,
            "fixed_before_results": True}
# family -> (collaborative branch, knowledge branch). The first one is the primary method.
FAMILIES = {"Ada_ItemCF_Content": ("F", "C"), "Ada_EASE_Content": ("E", "C"), "Ada_ItemCF_KG": ("F", "K")}
write_csv = lambda df, name, gz=False: _write_csv(df, name, gz)  # noqa: E731


def _write_csv(df, name, gz):
    import gzip
    path = RES / name
    text = df.to_csv(index=False, lineterminator="\n", float_format="%.6f")
    if gz:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            f.write(text.encode("utf-8"))
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- offline build
def prepare():
    """Gate 1 context + EASE (Gate 2 lambda) + KG-PPR (Gate 2 common damping), all normalized."""
    ctx = g1.prepare()
    b = ctx["bundle"]
    cfg2, sha2 = l2.load_frozen_config()
    lam, d = cfg2["ease"]["lambda"], cfg2["kg_ppr"]["strict_common_damping"]
    T = {}
    t = time.perf_counter()
    R, _ = collaborative.build_interactions(load_history(), b.all_ids)
    ctx["ease_B"] = ease.fit(ease.gram(R), lam)
    T["ease_build_seconds"] = time.perf_counter() - t
    raw = {"E": l2.score_matrix(b, ease.ease_scores, ctx["ease_B"])}
    ctx["kg_W"], T["kg_build_seconds"] = {}, {}
    for v in ("raw", "processed"):
        t = time.perf_counter()
        ctx["kg_W"][v], _ = kg.wine_ppr_matrix(kg.Graph(kg.load_triples(v), b.all_ids), d)
        T["kg_build_seconds"][v] = time.perf_counter() - t
        raw[f"K_{v}"] = l2.score_matrix(b, kg.kg_scores, ctx["kg_W"][v])
    ctx["raw"].update(raw)
    ctx["norm"].update({k: hybrid.minmax_rows(m, b.valid) for k, m in raw.items()})
    ctx.update({"gate2_cfg": cfg2, "gate2_sha": sha2, "ease_lambda": lam, "kg_damping": d, "T3": T})
    return ctx


def branches(ctx, family, variant):
    """(collaborative, knowledge) normalized score matrices of a family for one data variant."""
    cf, kn = FAMILIES[family]
    n = ctx["norm"]
    return n[cf], (n[f"C_{variant}"] if kn == "C" else n[f"K_{variant}"])


def metrics(b, S, ans, rows, tail_ans):
    r = evaluate.ranks_from_scores(S, b.valid, ans, rows)
    t = tail_ans[rows]
    return {**evaluate.summarize(r), "NDCG@10_head": evaluate.summarize(r[~t])["NDCG@10"],
            "NDCG@10_tail": evaluate.summarize(r[t])["NDCG@10"], "HR@10_tail": evaluate.summarize(r[t])["HR@10"]}


def grid(ctx, ans, rows, split):
    """Every tau and every fixed weight, for every family and variant, on the given rows."""
    b = ctx["bundle"]
    tail_ans = np.zeros(b.n, dtype=bool)
    tail_ans[rows] = b.is_tail[ans[rows]]
    out = []
    for fam in FAMILIES:
        for v in ("raw", "processed"):
            fn, cn = branches(ctx, fam, v)
            for tau in adaptive.TAUS:
                S = adaptive.adaptive_fuse(fn, cn, adaptive.gate(b.likes, tau)[None, :])
                out.append({"split": split, "family": fam, "variant": v, "kind": "adaptive", "parameter": "tau", "value": tau,
                            **metrics(b, S, ans, rows, tail_ans)})
            if fam == "Ada_ItemCF_Content":
                for w in range(adaptive.FIXED_STEPS + 1):
                    out.append({"split": split, "family": "Fix_ItemCF_Content", "variant": v, "kind": "fixed",
                                "parameter": "cf_weight", "value": w / adaptive.FIXED_STEPS,
                                **metrics(b, adaptive.fixed_fuse(fn, cn, w), ans, rows, tail_ans)})
    ref = metrics(b, ctx["raw"]["F"], ans, rows, tail_ans)
    return pd.DataFrame(out), ref


def select(df, ref):
    """Apply the predefined rule to one family x variant table. Returns the choice and its status."""
    d = df.copy()
    d["degenerate"] = (d["kind"] == "fixed") & d["value"].isin([0.0, 1.0])           # pure content / pure CF
    d["feasible"] = (d["NDCG@10"] >= ref["NDCG@10"] - CRITERIA["delta_overall_ndcg"]) & ~d["degenerate"]
    d["tail_gain"] = d["NDCG@10_tail"] - ref["NDCG@10_tail"]
    d["meets_tail_target"] = d["tail_gain"] >= CRITERIA["epsilon_tail_ndcg"]
    f = d[d["feasible"]].copy()
    if f.empty:
        return None, d
    f["t"], f["o"] = f["NDCG@10_tail"].round(12), f["NDCG@10"].round(12)
    # fixed parameter order: smaller tau first; for the fixed model, larger CF weight first
    f["p"] = np.where(f["kind"] == "adaptive", f["value"], -f["value"])
    best = f.sort_values(["t", "o", "p"], ascending=[False, False, True], kind="stable").iloc[0]
    return {"parameter": best["parameter"], "value": float(best["value"]),
            "A_overall_NDCG@10": float(best["NDCG@10"]), "A_tail_NDCG@10": float(best["NDCG@10_tail"]),
            "A_overall_diff_vs_itemcf": float(best["NDCG@10"] - ref["NDCG@10"]), "A_tail_gain_vs_itemcf": float(best["tail_gain"]),
            "A_meets_tail_target": bool(best["meets_tail_target"]), "feasible_settings": int(len(f))}, d


# ----------------------------------------------------------------------------- Stage A
def stage_a(ctx):
    b = ctx["bundle"]
    ans_a = evaluate.load_val_answer_cols(b, half="A")       # Validation B answers stay hidden
    rows_a = b.half == "A"
    t0 = time.perf_counter()
    tab, ref = grid(ctx, ans_a, rows_a, "A")
    chosen, parts = {}, []
    for (fam, v), g in tab.groupby(["family", "variant"], sort=False):
        chosen[fam, v], d = select(g, ref)
        parts.append(d)
    tab = pd.concat(parts, ignore_index=True)
    tab["selected_for_strict_pair"] = False
    for fam in tab["family"].unique():
        c = chosen[fam, "raw"]
        if c:
            tab.loc[(tab.family == fam) & (tab.value == c["value"]), "selected_for_strict_pair"] = True
    write_csv(tab, "tuning_validation_A.csv")
    seconds = time.perf_counter() - t0

    g1cfg, g1sha = g1.load_frozen_config()
    fams = {}
    for fam in tab["family"].unique():
        fams[fam] = {"strict_common": chosen[fam, "raw"], "strict_common_selected_on": "RAW variant, Validation A",
                     "separately_tuned": {v: chosen[fam, v] for v in ("raw", "processed")}}
    cfg = {
        "name": "P3 L2-B interaction-aware adaptive hybrid", "iteration": ITERATION,
        "method": "s(u,i) = g(i) * F_norm(u,i) + (1 - g(i)) * C_norm(u,i),  g(i) = HistoryLikes_i / (HistoryLikes_i + tau)",
        "gate_input": "HistoryLikes of the candidate wine (catalog.csv, ratings before 2020). Not the answer, not the user.",
        "normalization": "per-question min-max over the candidates, as in Gate 1; no popularity score branch",
        "tau_grid": adaptive.TAUS, "fixed_cf_weight_grid": [w / adaptive.FIXED_STEPS for w in range(adaptive.FIXED_STEPS + 1)],
        "criteria": CRITERIA,
        "selection_split": f"Validation A (odd question ids), n={int(rows_a.sum())}",
        "selection_rule": "non-degenerate settings with overall NDCG@10 >= item-CF - delta; highest tail NDCG@10; ties -> higher "
                          "overall NDCG@10 -> smaller tau (adaptive) / larger CF weight (fixed). No feasible setting -> none selected.",
        "non_inferiority_rule_on_B": "claimed only if the 95% CI lower bound of (model - item-CF) overall NDCG@10 is above -delta",
        "reference_on_A": ref,
        "primary_family": "Ada_ItemCF_Content", "fixed_reference_family": "Fix_ItemCF_Content",
        "families": fams,
        "branches": {"F": "item-CF (Gate 1)", "E": f"EASE, lambda={ctx['ease_lambda']} (Gate 2)", "C": "P2 feature content",
                     "K": f"KG-PPR, damping={ctx['kg_damping']} (Gate 2 common)"},
        "tie_break": "WineID ascending (PROVISIONAL, pending P4)", "k": 10,
        "gate1_config_sha256": g1sha, "gate2_config_sha256": ctx["gate2_sha"],
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED}, "inputs": l2.input_hashes(),
    }
    g1.write_json(cfg, CONFIG)
    digest = sha256_bytes(CONFIG)
    CONFIG_SHA.write_text(f"{digest}  candidate_config.json\n", encoding="utf-8", newline="\n")
    g1.write_json({"tuning_seconds": seconds, "settings": int(len(tab))}, RES / "stage_a_timings.json")
    pd.set_option("display.width", 250)
    print("item-CF on A:", {k: round(v, 4) for k, v in ref.items()})
    print(tab[["family", "variant", "parameter", "value", "NDCG@10", "NDCG@10_head", "NDCG@10_tail", "HR@10_tail", "feasible",
               "meets_tail_target", "selected_for_strict_pair"]].to_string(index=False, float_format="%.4f"))
    for fam, f in fams.items():
        print(fam, "| strict common:", f["strict_common"] and (f["strict_common"]["value"], f["strict_common"]["A_meets_tail_target"]),
              "| processed own:", f["separately_tuned"]["processed"] and f["separately_tuned"]["processed"]["value"])
    print("config frozen, sha256 =", digest)


# ----------------------------------------------------------------------------- Stage B
def load_frozen_config():
    digest = sha256_bytes(CONFIG)
    if CONFIG_SHA.read_text(encoding="utf-8").split()[0] != digest:
        raise RuntimeError("results/P3_L2B/candidate_config.json does not match its frozen SHA256; rerun Stage A")
    return json.loads(CONFIG.read_text(encoding="utf-8")), digest


def build_models(ctx, cfg):
    """name -> dict(S, family, variant, group, setting, gate)."""
    b = ctx["bundle"]
    g1cfg, _ = g1.load_frozen_config()
    M = {}
    keep = {"B0_MostPop": "", "B1_ItemCF": "", "Content_Raw": "raw", "Content_Processed": "processed",
            "M0_Hybrid_Raw": "raw", "M1_Hybrid_Processed": "processed"}
    for name, (S, _, desc) in g1.build_models(ctx, g1cfg).items():
        if name in keep:
            M[name] = dict(S=S, family=name.rsplit("_", 1)[0] if keep[name] else name, variant=keep[name], group="reference", setting=desc, tau=None)
    M["EASE"] = dict(S=ctx["raw"]["E"], family="EASE", variant="", group="reference", setting=f"lambda={ctx['ease_lambda']}", tau=None)
    for fam, f in cfg["families"].items():
        adaptive_kind = fam.startswith("Ada")
        base = "Ada_ItemCF_Content" if not adaptive_kind else fam
        todo = [("", f["strict_common"], "strict_controlled", lambda v: True)]
        todo.append(("sep", None, "separately_tuned", lambda v: True))
        for tag, common, group, _ in todo:
            for v in ("raw", "processed"):
                c = common if tag == "" else f["separately_tuned"][v]
                if c is None:
                    continue
                if tag == "sep" and f["strict_common"] and c["value"] == f["strict_common"]["value"]:
                    continue                                  # identical to the strict model
                fn, cn = branches(ctx, base, v)
                if adaptive_kind:
                    S, setting, tau = adaptive.adaptive_fuse(fn, cn, adaptive.gate(b.likes, c["value"])[None, :]), f"tau={c['value']:g}", c["value"]
                else:
                    w = int(round(c["value"] * adaptive.FIXED_STEPS))
                    S, setting, tau = adaptive.fixed_fuse(fn, cn, w), f"cf_weight={c['value']:.1f}", None
                M[f"{fam}{tag}_{v.capitalize()}"] = dict(S=S, family=fam, variant=v, group=group,
                                                         setting=setting + (" (common, from raw)" if tag == "" else ""), tau=tau)
    return M


def stage_b(ctx, write_rankings=False):
    cfg, digest = load_frozen_config()
    if cfg["inputs"] != l2.input_hashes():
        raise RuntimeError("inputs changed since the L2-B config was frozen")
    b, delta, eps = ctx["bundle"], CRITERIA["delta_overall_ndcg"], CRITERIA["epsilon_tail_ndcg"]
    ans = evaluate.load_val_answer_cols(b)
    all_rows = np.ones(b.n, dtype=bool)
    splits = {"A": b.half == "A", "B": b.half == "B", "all": all_rows}
    slices = evaluate.slice_masks(b, ans)
    models = build_models(ctx, cfg)

    ranks, orders, pq = {}, {}, {}
    for name, m in models.items():
        if not np.isfinite(m["S"]).all():
            raise FloatingPointError(f"non-finite score in {name}")
        ranks[name] = evaluate.ranks_from_scores(m["S"], b.valid, ans, all_rows)
        orders[name] = hybrid.order_matrix(m["S"], b.valid)
        pq[name] = evaluate.per_question(ranks[name])
        pos = (b.items[orders[name][0]] == b.items[ans][:, None]).argmax(axis=1) + 1
        assert np.array_equal(pos, ranks[name]), name

    main, sl = [], []
    for name, m in models.items():
        for sp, rows in splits.items():
            tail = rows & slices["tail items"]
            main.append({"model": name, "family": m["family"], "variant": m["variant"], "group": m["group"], "setting": m["setting"],
                         "split": sp, "n": int(rows.sum()), **evaluate.summarize(ranks[name][rows]),
                         "NDCG@10_head": evaluate.summarize(ranks[name][rows & slices["head items"]])["NDCG@10"],
                         "HR@10_head": evaluate.summarize(ranks[name][rows & slices["head items"]])["HR@10"],
                         "NDCG@10_tail": evaluate.summarize(ranks[name][tail])["NDCG@10"],
                         "HR@10_tail": evaluate.summarize(ranks[name][tail])["HR@10"],
                         "tail_hits": int((ranks[name][tail] <= 10).sum()),
                         **evaluate.topk_stats(orders[name][0], b, rows)})
            for sname, smask in slices.items():
                sel = rows & smask
                sl.append({"model": name, "family": m["family"], "variant": m["variant"], "group": m["group"], "split": sp,
                           "slice": sname, "n": int(sel.sum()), **evaluate.summarize(ranks[name][sel])})
    main, sl = pd.DataFrame(main), pd.DataFrame(sl)
    write_csv(main, "model_comparison.csv")
    write_csv(sl, "slice_results.csv")
    old = pd.read_csv(ROOT / "results" / "P3_L2" / "model_comparison.csv").set_index(["model", "split"])
    reg = max(abs(r[m] - old.loc[(r["model"], r["split"]), m]) for _, r in main[main.group == "reference"].iterrows() for m in METRICS)
    assert reg < 1e-6, f"reference models differ from Gate 2 (max abs diff {reg})"

    tail_ans = b.is_tail[ans]
    write_csv(pd.concat([pd.DataFrame({
        "model": name, "question_id": b.qids, "half": b.half, "answer_pop_group": np.where(tail_ans, "tail", "head"),
        "history_len": b.hlen, "ground_truth_rank": ranks[name], "HR@10": pq[name]["HR@10"].astype(int),
        "NDCG@10": pq[name]["NDCG@10"], "MRR": pq[name]["MRR"]}) for name in models], ignore_index=True),
        "per_question_metrics.csv.gz", gz=True)
    write_csv(pd.DataFrame([{"model": name, "question_id": q, "top10_wine_ids": " ".join(map(str, b.items[orders[name][0][i, :10]])),
                             "ground_truth_rank": int(ranks[name][i])} for name in models for i, q in enumerate(b.qids)]),
              "validation_top10.csv.gz", gz=True)

    # ---- predefined comparisons (all saved, whatever the sign)
    STRICT = "STRICT CONTROLLED raw vs processed: same backbone, same tau / weight, same gate"
    pairs = []
    for fam in FAMILIES:
        P, Rw = f"{fam}_Processed", f"{fam}_Raw"
        if P not in models:
            continue
        pairs += [(P, "B1_ItemCF", "adaptive vs item-CF (primary reference)"), (Rw, "B1_ItemCF", "adaptive vs item-CF (primary reference)"),
                  (P, "EASE", "adaptive vs EASE"), (Rw, "EASE", "adaptive vs EASE"), (P, Rw, STRICT),
                  (P, "M1_Hybrid_Processed", "adaptive vs Gate 1 fixed three-branch hybrid")]
        if "Fix_ItemCF_Content_Processed" in models:
            pairs += [(P, "Fix_ItemCF_Content_Processed", "adaptive vs fixed two-branch fusion (item-CF + content)"),
                      (Rw, "Fix_ItemCF_Content_Raw", "adaptive vs fixed two-branch fusion (item-CF + content)")]
        if fam != "Ada_ItemCF_Content" and "Ada_ItemCF_Content_Processed" in models:
            pairs.append((P, "Ada_ItemCF_Content_Processed", "secondary adaptive vs primary adaptive"))
    if "Fix_ItemCF_Content_Processed" in models:
        pairs += [("Fix_ItemCF_Content_Processed", "B1_ItemCF", "fixed two-branch vs item-CF"),
                  ("Fix_ItemCF_Content_Raw", "B1_ItemCF", "fixed two-branch vs item-CF"),
                  ("Fix_ItemCF_Content_Processed", "Fix_ItemCF_Content_Raw", STRICT.replace("gate", "weight"))]
    for fam in list(FAMILIES) + ["Fix_ItemCF_Content"]:
        if f"{fam}sep_Processed" in models:
            pairs += [(f"{fam}sep_Processed", f"{fam}_Raw", "NOT controlled: processed uses its own selected setting"),
                      (f"{fam}sep_Processed", "B1_ItemCF", "separately tuned vs item-CF")]
    pairs += [("EASE", "B1_ItemCF", "reference"), ("Content_Processed", "Content_Raw", "reference (Gate 1)")]
    boot = []
    for x, y, note in pairs:
        for sp in ("B", "A"):
            for sname in slices if sp == "B" else ("overall", "head items", "tail items"):
                sel = splits[sp] & slices[sname]
                for metric in METRICS:
                    boot.append({"comparison": f"{x} - {y}", "note": note, "split": sp, "slice": sname, "metric": metric,
                                 **evaluate.paired_bootstrap(pq[x][metric][sel], pq[y][metric][sel], N_BOOT, SEED)})
    g1.write_json({"method": "paired bootstrap over questions, percentile 95% CI", "n_boot": N_BOOT, "seed": SEED,
                   "iteration": ITERATION,
                   "caution": "Validation B has been looked at in three earlier rounds; intervals are not corrected for multiple "
                              "comparisons. A CI that contains 0 is NOT evidence of no loss.",
                   "results": boot}, RES / "bootstrap_results.json")
    bd = pd.DataFrame(boot).set_index(["comparison", "split", "slice", "metric"])

    # ---- acceptance check on Validation B against the criteria frozen in Stage A
    acc = []
    for name, m in models.items():
        c = f"{name} - B1_ItemCF"
        if (c, "B", "overall", "NDCG@10") not in bd.index:
            continue
        o, t, h = (bd.loc[(c, "B", s, "NDCG@10")] for s in ("overall", "tail items", "head items"))
        th = bd.loc[(c, "B", "tail items", "HR@10")]
        acc.append({"model": name, "group": m["group"], "setting": m["setting"],
                    "overall_diff": o["diff"], "overall_ci_low": o["ci95_low"], "overall_ci_high": o["ci95_high"],
                    "non_inferior_overall (ci_low > -delta)": bool(o["ci95_low"] > -delta),
                    "overall_point_within_tolerance": bool(o["diff"] >= -delta),
                    "tail_diff": t["diff"], "tail_ci_low": t["ci95_low"], "tail_ci_high": t["ci95_high"],
                    "tail_target_met_point (diff >= epsilon)": bool(t["diff"] >= eps),
                    "tail_gain_ci_excludes_0": bool(t["ci95_low"] > 0),
                    "tail_HR_diff": th["diff"], "tail_HR_ci_low": th["ci95_low"], "tail_HR_ci_high": th["ci95_high"],
                    "head_diff": h["diff"], "head_ci_low": h["ci95_low"], "head_ci_high": h["ci95_high"],
                    "head_loss_ci_excludes_0": bool(h["ci95_high"] < 0)})
    acc = pd.DataFrame(acc)
    write_csv(acc, "acceptance_check_B.csv")

    # ---- trade-off curves on B, computed after the freeze (descriptive, not used for selection)
    tb, refb = grid(ctx, ans, splits["B"], "B (post-freeze, not used for selection)")
    cov = []
    for _, r in tb.iterrows():
        fam = "Ada_ItemCF_Content" if r["kind"] == "fixed" else r["family"]
        fn, cn = branches(ctx, fam, r["variant"])
        S = adaptive.adaptive_fuse(fn, cn, adaptive.gate(b.likes, r["value"])[None, :]) if r["kind"] == "adaptive" \
            else adaptive.fixed_fuse(fn, cn, int(round(r["value"] * adaptive.FIXED_STEPS)))
        cov.append(evaluate.topk_stats(hybrid.order_matrix(S, b.valid)[0], b, splits["B"]))
    tb = pd.concat([tb, pd.DataFrame(cov)], axis=1)
    tb["overall_diff_vs_itemcf"] = tb["NDCG@10"] - refb["NDCG@10"]
    tb["tail_diff_vs_itemcf"] = tb["NDCG@10_tail"] - refb["NDCG@10_tail"]
    write_csv(tb, "tradeoff_B_postfreeze.csv")

    # ---- mechanism analysis
    prim = cfg["families"]["Ada_ItemCF_Content"]["strict_common"]
    mech = {"criteria": CRITERIA, "primary_tau": prim and prim["value"]}
    gate_rows = []
    for tau in adaptive.TAUS:
        g = adaptive.gate(b.likes, tau)
        for grp, mask in (("head", ~b.is_tail), ("tail", b.is_tail)):
            q = np.percentile(g[mask], [0, 10, 25, 50, 75, 90, 100])
            gate_rows.append({"tau": tau, "candidate_pop_group": grp, "n_wines": int(mask.sum()), "g_mean": float(g[mask].mean()),
                              **{f"g_p{p}": float(x) for p, x in zip((0, 10, 25, 50, 75, 90, 100), q)}})
    write_csv(pd.DataFrame(gate_rows), "gate_distribution.csv")
    write_csv(pd.DataFrame({"WineID": b.items, "HistoryLikes": b.likes.astype(int), "PopGroup": np.where(b.is_tail, "tail", "head"),
                            **{f"g_tau{t}": adaptive.gate(b.likes, t) for t in adaptive.TAUS}}), "gate_by_wine.csv")
    B = splits["B"]
    hit = {n: ranks[n] <= 10 for n in models}
    kg_hit = evaluate.ranks_from_scores(ctx["raw"]["K_processed"], b.valid, ans, all_rows) <= 10
    comp = {}
    for grp, mask in (("all", B), ("head", B & ~tail_ans), ("tail", B & tail_ans)):
        cf, cp = hit["B1_ItemCF"][mask], hit["Content_Processed"][mask]
        comp[grp] = {"n": int(mask.sum()), "itemcf_hits": int(cf.sum()), "content_processed_hits": int(cp.sum()),
                     "kg_ppr_processed_hits": int(kg_hit[mask].sum()), "ease_hits": int(hit["EASE"][mask].sum()),
                     "content_hit_itemcf_miss": int((cp & ~cf).sum()), "kg_hit_itemcf_miss": int((kg_hit[mask] & ~cf).sum()),
                     "any_of_itemcf_content_kg (oracle, not achievable)": int((cf | cp | kg_hit[mask]).sum())}
        for n in models:
            if models[n]["group"] != "reference":
                h_ = hit[n][mask]
                comp[grp][n] = {"hits": int(h_.sum()), "gained_vs_itemcf": int((h_ & ~cf).sum()), "lost_vs_itemcf": int((~h_ & cf).sum()),
                                "captures_content_only_hits": int((h_ & cp & ~cf).sum())}
    mech["hit_complementarity_B"] = comp
    exp_rows = []
    mB = main[main.split == "B"].set_index("model")
    for n in models:
        r, ref_ = mB.loc[n], mB.loc["B1_ItemCF"]
        o = orders[n][0][B][:, :10]
        tail_slots = int(b.is_tail[o].sum())
        tail_hits = int((hit[n] & B & tail_ans).sum())
        exp_rows.append({"model": n, "group": models[n]["group"], "TailShare@10": r["TailShare@10"], "Coverage@10": r["Coverage@10"],
                         "tail_slots_in_top10": tail_slots, "tail_answer_hits": tail_hits,
                         "tail_hits_per_1000_tail_slots": 1000 * tail_hits / tail_slots if tail_slots else np.nan,
                         "tail_answers_share_of_questions": float(tail_ans[B].mean()),
                         "TailShare_diff_vs_itemcf": r["TailShare@10"] - ref_["TailShare@10"],
                         "tail_HR_diff_vs_itemcf": r["HR@10_tail"] - ref_["HR@10_tail"],
                         "head_HR_diff_vs_itemcf": r["HR@10_head"] - ref_["HR@10_head"],
                         "median_rank_tail_answers": float(np.median(ranks[n][B & tail_ans])),
                         "median_rank_head_answers": float(np.median(ranks[n][B & ~tail_ans]))})
    write_csv(pd.DataFrame(exp_rows), "exposure_vs_accuracy_B.csv")

    # ---- case studies (answers used for analysis only; selection rule is fixed and deterministic)
    cases = []
    PRIM, FIX = "Ada_ItemCF_Content_Processed", "Fix_ItemCF_Content_Processed"
    # models tried in this order for each case type; the first one that has such a question is used
    CASE_MODELS = [PRIM, "Ada_ItemCF_Contentsep_Processed", "Ada_ItemCF_KG_Processed"]
    if PRIM in models:
        wines = load_wines().set_index("WineID")
        name_of = lambda w: f"{wines.loc[w, 'WineName']} ({wines.loc[w, 'Type']}, {wines.loc[w, 'Country']})"  # noqa: E731
        col = {w: j for j, w in enumerate(b.items)}
        rc = ranks["B1_ItemCF"].astype(float)
        rf = ranks[FIX].astype(float) if FIX in models else rc
        idx = np.flatnonzero(B)
        pick = lambda cond, key: (int(idx[cond[idx]][np.argmax(key[idx][cond[idx]])]) if cond[idx].any() else None)  # noqa: E731
        rules = [("helps: tail answer, item-CF outside top-10, adaptive inside (largest rank gain)",
                  lambda ra: ((rc > 10) & (ra <= 10) & tail_ans, rc - ra)),
                 ("hurts: head answer, item-CF inside top-10, adaptive outside (largest rank loss)",
                  lambda ra: ((rc <= 10) & (ra > 10) & ~tail_ans, ra - rc)),
                 ("differs from fixed fusion: adaptive inside top-10, fixed two-branch outside (largest rank gap)",
                  lambda ra: ((ra <= 10) & (rf > 10), rf - ra)),
                 ("differs from fixed fusion (other direction): fixed inside top-10, adaptive outside (largest rank gap)",
                  lambda ra: ((rf <= 10) & (ra > 10), ra - rf))]
        for label, rule in rules:
            used, i, tried = None, None, []
            for mname in CASE_MODELS:
                if mname not in models:
                    continue
                cond, key = rule(ranks[mname].astype(float))
                tried.append({"model": mname, "setting": models[mname]["setting"], "questions_matching": int(cond[idx].sum())})
                if i is None and cond[idx].any():
                    used, i = mname, pick(cond, key)
            if i is None:
                cases.append({"case": label, "found": False, "tried": tried})
                continue
            fam = models[used]["family"]
            g = adaptive.gate(b.likes, models[used]["tau"])
            fn, cn = branches(ctx, fam, "processed")
            a = ans[i]
            top = lambda n: [{"WineID": int(w), "name": name_of(w), "HistoryLikes": int(b.likes[col[w]]),  # noqa: E731
                              "pop_group": "tail" if b.is_tail[col[w]] else "head", "gate_g": float(g[col[w]])}
                             for w in b.items[orders[n][0][i, :5]]]
            cases.append({"case": label, "found": True, "adaptive_model_used": used, "adaptive_setting": models[used]["setting"],
                          "is_primary_model": used == PRIM, "tried": tried,
                          "question_id": b.qids[i], "history_len": int(b.hlen[i]),
                          "history": [name_of(w) for w in b.hist[i]],
                          "answer": {"WineID": int(b.items[a]), "name": name_of(b.items[a]), "HistoryLikes": int(b.likes[a]),
                                     "pop_group": "tail" if b.is_tail[a] else "head", "gate_g": float(g[a]),
                                     "collaborative_norm": float(fn[i, a]), "knowledge_norm": float(cn[i, a]),
                                     "adaptive_score": float(models[used]["S"][i, a])},
                          "answer_rank": {"item_cf": int(rc[i]), "content_processed": int(ranks["Content_Processed"][i]),
                                          "fixed_two_branch": int(rf[i]), "adaptive": int(ranks[used][i]),
                                          "primary_adaptive": int(ranks[PRIM][i]), "ease": int(ranks["EASE"][i])},
                          "top5": {"item_cf": top("B1_ItemCF"), "adaptive": top(used), **({"fixed_two_branch": top(FIX)} if FIX in models else {})}})
    g1.write_json({"note": "Selected by fixed rules on Validation B after the freeze. Answers are used here for analysis only, "
                           "never by a recommender. For each case type the models in case_models are tried in order.", "case_models": CASE_MODELS if PRIM in models else [], "cases": cases}, RES / "case_studies.json")
    g1.write_json(mech, RES / "mechanism_analysis.json")

    # ---- latency of the primary model (single-question path) and its agreement with the batch ranking
    lat = {}
    if PRIM in models:
        Xp, S, tau = ctx["feats"]["processed"], ctx["S"], models[PRIM]["tau"]
        o, nv = orders[PRIM]
        t_all = np.empty(b.n)
        for i in range(b.n):
            v = b.valid[i]
            cand, c, h = b.items[v], b.item_rows[v], b.hist_rows[i]
            t = time.perf_counter()
            ranked, _ = adaptive.recommend(collaborative.cf_scores(S, h, c), content.content_scores(Xp, h, c), b.likes[v], tau, cand)
            t_all[i] = time.perf_counter() - t
            assert np.array_equal(ranked, b.items[o[i, :nv[i]]]), "single-question and batch rankings differ"
        lat = {"model": PRIM, "latency_ms_mean": float(t_all.mean() * 1e3), "latency_ms_p50": float(np.percentile(t_all, 50) * 1e3),
               "latency_ms_p95": float(np.percentile(t_all, 95) * 1e3), "latency_ms_max": float(t_all.max() * 1e3)}

    rank_files = {}
    if write_rankings:
        for name in models:
            path = RES / "rankings" / f"validation_rankings_{name}.jsonl.gz"
            predict.write_rankings(path, b, orders[name][0], orders[name][1], name)
            rank_files[name] = sha256_bytes(path)
    ta = json.loads((RES / "stage_a_timings.json").read_text(encoding="utf-8"))
    g1.write_json({
        "note": "Wall time, one machine, CPU only. The adaptive model adds one vector of 911 gate values (computed once from "
                "catalog.csv) to the Gate 1 branches; no training.",
        "offline_build_seconds": {"item_cf_similarity": ctx["T"]["cf_matrix_build_seconds"], "feature_loading": ctx["T"]["feature_load_seconds"],
                                  "gate_vector": "negligible (911 divisions)", "ease_for_secondary": ctx["T3"]["ease_build_seconds"],
                                  "kg_ppr_for_secondary": ctx["T3"]["kg_build_seconds"]},
        "tuning_validation_A": ta, "inference_single_question": lat,
        "money_usd": 0, "llm_tokens": 0, "gpu": "none", "environment": g1.environment()}, RES / "cost_log.json")
    det = ["candidate_config.json", "tuning_validation_A.csv", "model_comparison.csv", "slice_results.csv", "bootstrap_results.json",
           "acceptance_check_B.csv", "tradeoff_B_postfreeze.csv", "gate_distribution.csv", "gate_by_wine.csv",
           "exposure_vs_accuracy_B.csv", "mechanism_analysis.json", "case_studies.json", "per_question_metrics.csv.gz",
           "validation_top10.csv.gz"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    g1.write_json({
        "experiment": "P3 L2-B interaction-aware adaptive hybrid, validation only (Gate 3)", "iteration": ITERATION,
        "base_commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "gate1_commit": "dbce92d", "gate2_commit": "431d361",
        "commands": ["python model/p3/run_l2b.py --stage all", "python -m pytest model/p3/tests -q"],
        "full_rankings": "not committed and not written by default; rebuild with "
                         "`python model/p3/run_l2b.py --stage B --write-rankings` -> results/P3_L2B/rankings/*.jsonl.gz",
        "full_rankings_sha256": rank_files, "answers_of_test_split_read": False, "test_evaluation_run": False,
        "frozen_config_sha256": digest, "criteria": CRITERIA, "reference_regression_max_abs_diff_vs_gate2": float(reg),
        "seed": SEED, "n_boot": N_BOOT, "inputs": l2.input_hashes(),
        "deterministic_outputs_sha256": {n: sha256_bytes(RES / n) for n in det},
        "models": {n: {k: m[k] for k in ("family", "variant", "group", "setting")} for n, m in models.items()},
        "environment": g1.environment()}, RES / "experiment_manifest.json")

    pd.set_option("display.width", 250)
    cols = ["model", "group", "setting", "HR@10", "NDCG@10", "NDCG@10_head", "NDCG@10_tail", "HR@10_tail", "tail_hits", "Coverage@10", "TailShare@10"]
    print("\nValidation B (n=%d)\n" % B.sum(), main[main.split == "B"][cols].to_string(index=False, float_format="%.4f"))
    print("\nacceptance check on B (vs item-CF; delta=%.3f, epsilon=%.3f)\n" % (delta, eps),
          acc.drop(columns=["group", "setting"]).to_string(index=False, float_format="%.4f"))
    q = bd.reset_index()
    q = q[(q.split == "B") & (q.metric == "NDCG@10") & q.slice.isin(["overall", "head items", "tail items"])]
    print(q[["comparison", "slice", "diff", "ci95_low", "ci95_high"]].to_string(index=False, float_format="%.4f"))
    print("latency:", lat)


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

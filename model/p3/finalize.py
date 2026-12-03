"""P3 L3 finalization: consolidate every round, check the ranking export, audit, draw the summary figures.

Reads the saved outputs of Gate 1 .. L2-D (nothing is re-tuned or re-evaluated on new data) and writes
results/P3_Final/. Validation only; the test split is not touched.

    python model/p3/finalize.py                 # tables, figures, export check, audit
    python model/p3/finalize.py --run-tests     # also runs the unit tests and records the outcome
"""
import argparse
import gzip
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
import export_rankings
import p3data
import recommend
from p3data import ROOT, sha256_bytes

# P2 also has a module called draw_pipeline (EDA/); load P3's own by path
_spec = importlib.util.spec_from_file_location("p3_draw_pipeline", Path(__file__).resolve().parent / "draw_pipeline.py")
_dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dp)
MUTED, arrow, box, label = _dp.MUTED, _dp.arrow, _dp.box, _dp.label

RES = ROOT / "results"
OUT = RES / "P3_Final"
FIG = OUT / "figures"
ROUNDS = [  # (label, folder, main table, commit, what the round was)
    ("L1 Gate 1", "P3", "validation_results.csv", "dbce92d", "P2 reproduction + fixed-weight hybrid"),
    ("L2-A Gate 2", "P3_L2", "model_comparison.csv", "431d361", "EASE, KG-PPR, text embeddings"),
    ("L2-B Gate 3", "P3_L2B", "model_comparison.csv", "a64a0cf", "interaction-aware adaptive hybrid"),
    ("L2-C Gate 4", "P3_L2C", "model_comparison.csv", "af63f6d", "LightFM, tuned item-KNN, RP3beta, SLIM"),
    ("L2-D Gate 5", "P3_L2D", "model_comparison.csv", "(this branch)", "feature-enhanced EASE"),
]
EVIDENCE = {"A": "selection half (settings were chosen on it; optimistic)",
            "B": "held-out half, exploratory (looked at in every round; not independent test evidence)",
            "all": "A and B pooled (descriptive only)"}
METRIC_COLS = ["HR@10", "NDCG@10", "MRR", "NDCG@10_head", "NDCG@10_tail", "Coverage@10", "TailShare@10"]
RAW_PROC = [  # (round, folder, processed model, raw model, label, controlled?)
    ("L1 Gate 1", "P3", "Content_Processed", "Content_Raw", "Feature content (cosine)", True),
    ("L1 Gate 1", "P3", "M1_Hybrid_Processed", "M0_Hybrid_Raw", "Fixed hybrid: content + item-CF + popularity", True),
    ("L2-A Gate 2", "P3_L2", "KGPPR_Processed", "KGPPR_Raw", "KG-PPR", True),
    ("L2-A Gate 2", "P3_L2", "Text_Processed", "Text_Raw", "Text embedding (e5-small-v2)", True),
    ("L2-A Gate 2", "P3_L2", "HybKG_Processed", "HybKG_Raw", "Fixed hybrid with KG-PPR in the content slot", True),
    ("L2-A Gate 2", "P3_L2", "HybText_Processed", "HybText_Raw", "Fixed hybrid with text embedding in the content slot", True),
    ("L2-B Gate 3", "P3_L2B", "Fix_ItemCF_Content_Processed", "Fix_ItemCF_Content_Raw", "Fixed two-branch: item-CF + content", True),
    ("L2-B Gate 3", "P3_L2B", "Ada_ItemCF_Content_Processed", "Ada_ItemCF_Content_Raw", "Adaptive: item-CF + content", True),
    ("L2-B Gate 3", "P3_L2B", "Ada_EASE_Content_Processed", "Ada_EASE_Content_Raw", "Adaptive: EASE + content", True),
    ("L2-B Gate 3", "P3_L2B", "Ada_ItemCF_KG_Processed", "Ada_ItemCF_KG_Raw", "Adaptive: item-CF + KG-PPR", True),
    ("L2-C Gate 4", "P3_L2C", "LF2", "LF1", "LightFM (identity + metadata)", True),
    ("L2-D Gate 5", "P3_L2D", "FE_EASEmax_Processed", "FE_EASEmax_Raw", "Feature-enhanced EASE, rho = 0.3", True),
    ("L2-D Gate 5", "P3_L2D", "FE_EASE_Processed", "FE_EASE_Raw", "Feature-enhanced EASE, rho = 3", True),
]
HYPOTHESES = [
    ("L0", "Repository and data acceptance; P2's Content+Pop can be reproduced under P2's own rules.",
     "45 data checks; 105 cells of P2's table", "45 / 45 checks pass. 99 / 105 cells identical, 6 cells differ by 0.0001-0.0002 (also when P2's unchanged script is rerun).",
     "Reproduced, with a documented float32 near-tie difference."),
    ("L1 Gate 1", "A fixed-weight hybrid (content + item-CF + popularity) benefits from P2's processed features.",
     "Strict raw vs processed, same weights; paired bootstrap on Validation B",
     "Content alone: +0.0087 [+0.0022, +0.0148]. Hybrid: +0.0024 [-0.0015, +0.0063]. Hybrid vs item-CF: +0.0008 [-0.0034, +0.0047].",
     "Supported for the content model only. Not supported for the hybrid; the hybrid does not beat item-CF."),
    ("L2-A Gate 2", "A knowledge-graph or text representation of the same metadata carries a stronger signal than feature vectors; EASE beats item-CF.",
     "Same protocol; strict raw vs processed per representation",
     "KG-PPR 0.0355 and text 0.0368 vs processed features 0.0467. KG -0.0008, text -0.0005 (processed - raw). EASE - item-CF +0.0044 [-0.0003, +0.0090], tail -0.0029.",
     "Not supported. Processed feature vectors are the best knowledge signal; EASE is slightly more accurate but loses tail and coverage."),
    ("L2-B Gate 3", "Giving wines with few likes more weight on the knowledge score improves tail NDCG by >= 0.005 while overall loss stays <= 0.005 (vs item-CF).",
     "delta = epsilon = 0.005 fixed in advance; selection on Validation A",
     "0 of 58 settings meet both on A. Primary model (tau = 1): overall +0.0014, tail +0.0001. More tail exposure (3.3x) but only 6 -> 8 tail hits.",
     "Not supported."),
    ("L2-C Gate 4", "A model that learns metadata embeddings (LightFM) uses P2's features better; a stronger CF beats item-CF or EASE.",
     "7 primary comparisons fixed in advance, Holm-corrected; LightFM with 3 seeds",
     "LightFM processed - raw +0.0028 [-0.0021, +0.0078] (A: -0.0040). LightFM - item-CF -0.0087. RP3beta - item-CF +0.0029 (Holm p = 1). Only LightFM < EASE is significant.",
     "Not supported. No model clearly beats item-CF or EASE."),
    ("L2-D Gate 5", "Putting the metadata into EASE's item-item learning problem improves overall and tail NDCG together, more so with processed features.",
     "Gate 3 criteria unchanged; rho selected on Validation A on the raw variant",
     "rho = 3 (raw): tail +0.0135 [+0.0075, +0.0204], overall -0.0059 [-0.0122, +0.0002] vs item-CF. rho = 0.3: overall +0.0049 / +0.0046, tail +0.0021 / +0.0030; vs EASE same overall, tail +0.0050 / +0.0059. Processed - raw: -0.0183 at rho = 3, -0.0003 at rho = 0.3.",
     "Partly supported: the first method that moves tail answers up. The pre-set criteria are met on A but not on B (overall loss 0.0059 > 0.005). No evidence that processed beats raw."),
]


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(df, name):
    (OUT / name).write_text(df.to_csv(index=False, lineterminator="\n", float_format="%.6f"), encoding="utf-8", newline="\n")


def wjson(obj, name):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- 1. consolidate
def consolidate():
    frames, seen = [], set()
    for rnd, folder, table, commit, what in ROUNDS:
        d = pd.read_csv(RES / folder / table)
        d = d[d["split"].isin(["A", "B"])].copy()
        d["first_reported"] = [(m not in seen) for m in d["model"]]
        seen |= set(d["model"])
        d = d[d["first_reported"]]
        for c in ("HR@10_tail", "tail_hits", "n_seeds"):
            if c not in d:
                d[c] = np.nan
        d.insert(0, "round", rnd)
        d["round_topic"], d["commit"] = what, commit
        d["evidence_level"] = d["split"].map(EVIDENCE)
        frames.append(d[["round", "round_topic", "commit", "model", "group", "setting", "split", "evidence_level", "n", *METRIC_COLS,
                         "HR@10_tail", "tail_hits", "n_seeds"]])
    allm = pd.concat(frames, ignore_index=True)
    allm["n_seeds"] = allm["n_seeds"].fillna(1).astype(int)
    write_csv(allm, "all_models_validation.csv")

    rows = []
    for rnd, folder, p, r, lab, controlled in RAW_PROC:
        b = pd.concat([pd.DataFrame(jload(RES / f / "bootstrap_results.json")["results"]) for f in dict.fromkeys([folder, "P3_L2D"])])
        b = b[(b.comparison == f"{p} - {r}") & (b.metric == "NDCG@10")].drop_duplicates(["split", "slice"]).set_index(["split", "slice"])
        if b.empty:
            continue
        get = lambda sp, sl, k: (float(b.loc[(sp, sl), k]) if (sp, sl) in b.index else np.nan)  # noqa: E731
        m = allm[(allm.split == "B")].set_index("model")
        rows.append({"round": rnd, "model": lab, "raw_model": r, "processed_model": p, "strict_controlled": controlled,
                     "NDCG@10_raw_B": m.loc[r, "NDCG@10"], "NDCG@10_processed_B": m.loc[p, "NDCG@10"],
                     "diff_B": get("B", "overall", "diff"), "ci95_low_B": get("B", "overall", "ci95_low"), "ci95_high_B": get("B", "overall", "ci95_high"),
                     "tail_diff_B": get("B", "tail items", "diff"), "tail_ci95_low_B": get("B", "tail items", "ci95_low"),
                     "tail_ci95_high_B": get("B", "tail items", "ci95_high"),
                     "diff_A": get("A", "overall", "diff"), "ci95_low_A": get("A", "overall", "ci95_low"), "ci95_high_A": get("A", "overall", "ci95_high")})
    rp = pd.DataFrame(rows)
    rp["B_ci_excludes_0"] = (rp.ci95_low_B > 0) | (rp.ci95_high_B < 0)
    rp["same_sign_on_A_and_B"] = np.sign(rp.diff_A) == np.sign(rp.diff_B)
    write_csv(rp, "raw_vs_processed_all.csv")
    write_csv(pd.DataFrame(HYPOTHESES, columns=["round", "hypothesis", "criterion", "result_validation_B", "verdict"]), "hypotheses_summary.csv")
    return allm, rp


# ----------------------------------------------------------------------------- 2. costs
def costs():
    g1, l2, l2b, l2c, l2d = (jload(RES / f / "cost_log.json") for f in ("P3", "P3_L2", "P3_L2B", "P3_L2C", "P3_L2D"))
    p2 = jload(ROOT / "EDA" / "processed" / "cost_log.json")
    p2_fe = p2.get("total_seconds")
    ob2, lat2 = l2["offline_build_seconds"], l2["inference_single_question"]
    obc, latc = l2c["offline_build_seconds"], l2c["inference_single_question"]
    lfm = obc["lightfm_train_per_run_mean"]
    lf_key = [k for k in lfm if k.startswith("LF2") and "d32" in k][0]
    rows = [  # model, feature preprocessing s, model build s, training s, online ms mean, online ms p95, source
        ("MostPop", 0, 0, 0, lat2["B0_MostPop"], "results/P3_L2/cost_log.json"),
        ("Item-CF", 0, ob2["item_cf_similarity"], 0, lat2["B1_ItemCF"], "results/P3_L2/cost_log.json"),
        ("Feature content (P2 raw / processed)", p2_fe, ob2["feature_loading"]["processed"], 0, lat2["Content_Processed"], "EDA/processed/cost_log.json + results/P3_L2"),
        ("Fixed hybrid (Gate 1)", p2_fe, ob2["item_cf_similarity"] + ob2["feature_loading"]["processed"], 0, lat2["M1_Hybrid_Processed"], "results/P3_L2/cost_log.json"),
        ("EASE", 0, ob2["ease"]["gram_RtR"] + ob2["ease"]["cholesky_solve_per_lambda"]["300"], 0, lat2["EASE"], "results/P3_L2/cost_log.json"),
        ("KG-PPR", p2_fe, ob2["kg"]["graph_build"]["processed"] + ob2["kg"]["ppr_all_1007_seeds"]["processed_0.5"], 0, lat2["KGPPR_Processed"], "results/P3_L2/cost_log.json"),
        ("Text embedding (e5-small-v2)", (p2_fe or 0) + ob2["text"]["encode_1007_cards"]["processed"], ob2["text"]["load_cached_embeddings"]["processed"], 0, lat2["Text_Processed"], "results/P3_L2/cost_log.json"),
        ("Adaptive hybrid (L2-B)", p2_fe, ob2["item_cf_similarity"] + ob2["feature_loading"]["processed"], 0, l2b["inference_single_question"], "results/P3_L2B/cost_log.json"),
        ("Item-KNN (tuned)", 0, obc["ItemKNN_Tuned"], 0, latc["ItemKNN_Tuned"], "results/P3_L2C/cost_log.json"),
        ("RP3beta", 0, obc["RP3beta"], 0, latc["RP3beta"], "results/P3_L2C/cost_log.json"),
        ("SLIM-ElasticNet", 0, 0, obc["SLIM_ElasticNet"], latc["SLIM_ElasticNet"], "results/P3_L2C/cost_log.json"),
        ("LightFM LF2 (per seed)", p2_fe, 0, lfm[lf_key], latc["LF2"], "results/P3_L2C/cost_log.json"),
        ("Feature-enhanced EASE", (p2_fe or 0) + l2d["feature_preprocessing_seconds"]["feature_gram_XXt"]["processed"],
         l2d["model_build_seconds"]["gram_RtR"] + l2d["model_build_seconds"]["cholesky_solve_per_setting"]["processed_0.3"], 0,
         l2d["online_inference_single_question"]["FE_EASEmax_Processed"], "results/P3_L2D/cost_log.json"),
    ]
    df = pd.DataFrame([{"model": m, "feature_preprocessing_seconds": fp, "model_build_seconds": mb, "training_seconds": tr,
                        "online_inference_ms_mean": lat["latency_ms_mean"], "online_inference_ms_p95": lat.get("latency_ms_p95"),
                        "source": src} for m, fp, mb, tr, lat, src in rows])
    df["note"] = ""
    df.loc[df.model.str.startswith("Text"), "note"] = "feature preprocessing includes encoding 1,007 cards on CPU (model download 129 MB)"
    df.loc[df.model.str.startswith("LightFM"), "note"] = "iterative training; a new user needs retraining or fold-in"
    df.loc[df.model.str.startswith("SLIM"), "note"] = "1,007 elastic-net regressions"
    write_csv(df, "cost_summary.csv")
    search = {"Gate 1 fusion grid": g1["tuning_validation_A"], "L2-A": l2["tuning_validation_A"], "L2-B": l2b["tuning_validation_A"],
              "L2-C": l2c["search_validation_A"], "L2-D": l2d["search_validation_A"],
              "note": "One-off search cost on Validation A; not part of model build or online inference."}
    wjson({"definitions": {
        "feature_preprocessing": "turning P1 wine attributes into the model's item representation (P2's feature engineering as reported by P2, "
                                 "plus text encoding or X X^T where a model needs it). Done once.",
        "model_build": "closed-form / counting work on the history matrix (similarity, Gram matrix, Cholesky solve, PageRank). Done once.",
        "training": "iterative optimization (LightFM epochs, SLIM regressions). Done once per seed.",
        "online_inference": "one question: score about 900 candidates and sort them (single-question code path, mean / p95 over 4,535 questions)."},
        "p2_feature_engineering_seconds_reported_by_P2": p2_fe, "hyperparameter_search": search,
        "machine": l2d["environment"], "money_usd": 0, "llm_generation_tokens": 0, "gpu": "none"}, "cost_definitions.json")
    return df


# ----------------------------------------------------------------------------- 3. candidates + export check
def candidates(allm):
    m = allm.set_index(["model", "split"])
    out = {"status": "CANDIDATES ONLY. The formal main method and the final configuration are NOT locked; "
                     "they are chosen by Peter and the team, not by this file.",
           "provisional_main_method": "ItemCF (as stated by Peter; not locked)",
           "api": "model/p3/recommend.py: recommend.build(name).recommend(history, candidates)",
           "tie_break": "WineID ascending (PROVISIONAL, pending P4)", "models": {}}
    for name, (kind, variant, gate_name, frozen) in recommend.CANDIDATES.items():
        rec = recommend.build(name)
        out["models"][name] = {
            "result_table_name": gate_name, "kind": kind, "features": variant, "setting": rec.setting, "setting_frozen_in": frozen,
            "hyperparameters_selected_on": "Validation A" if "candidate_config" in frozen else "not applicable",
            "validation_B": {k: float(m.loc[(gate_name, "B"), k]) for k in METRIC_COLS},
            "validation_A": {k: float(m.loc[(gate_name, "A"), k]) for k in METRIC_COLS}}
    wjson(out, "final_candidates.json")
    return out


def check_export(tmp_root=None):
    """Export validation rankings for every candidate, verify them, record hashes, delete the files."""
    bundle = p3data.load_bundle("val")
    ans = evaluate.load_val_answer_cols(bundle)                    # validation answers: analysis only
    answer = {q: int(bundle.items[a]) for q, a in zip(bundle.qids, ans)}
    gate_ranks = {}
    for folder in ("P3", "P3_L2", "P3_L2D"):
        d = pd.read_csv(RES / folder / "per_question_metrics.csv.gz")
        for name, g in d.groupby("model"):
            gate_ranks.setdefault(name, dict(zip(g["question_id"], g["ground_truth_rank"])))
    tmp = Path(tempfile.mkdtemp(prefix="p3_export_", dir=tmp_root))
    report = []
    try:
        for name, (_, _, gate_name, _) in recommend.CANDIDATES.items():
            info = export_rankings.export(name, "val", tmp)
            ok_set = ok_rank = n = 0
            with gzip.open(tmp / info["file"], "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    r = json.loads(line)
                    assert list(r) == ["question_id", "user_id", "model", "n_candidates", "ranked_wine_ids"]
                    ids = r["ranked_wine_ids"]
                    ok_set += (len(ids) == len(set(ids)) == r["n_candidates"]) and set(ids) == set(bundle.candidates(i).tolist())
                    ok_rank += ids.index(answer[r["question_id"]]) + 1 == gate_ranks[gate_name][r["question_id"]]
                    n += 1
            second = export_rankings.export(name, "val", tmp)       # byte-identical when written again
            report.append({**info, "lines": n, "complete_permutation_of_candidates": int(ok_set),
                           "answer_rank_equals_gate_result": int(ok_rank), "rewritten_file_identical": second["sha256"] == info["sha256"],
                           "all_checks_pass": bool(ok_set == n == ok_rank and n == bundle.n and second["sha256"] == info["sha256"])})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    wjson({"note": "Validation rankings exported with model/p3/export_rankings.py, verified, then deleted (about 7 MB per model). "
                   "Rebuild with: python model/p3/export_rankings.py --model all --split val --out <dir>",
           "schema": ["question_id", "user_id", "model", "n_candidates", "ranked_wine_ids"], "models": report}, "ranking_export_check.json")
    return report


# ----------------------------------------------------------------------------- 4. audit
def audit(run_tests):
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    gates = {}
    for rnd, folder, _, commit, _ in ROUNDS:
        man = jload(RES / folder / "experiment_manifest.json")
        bad = [n for n, h in man["deterministic_outputs_sha256"].items() if sha256_bytes(RES / folder / n) != h]
        cfg_ok = (RES / folder / "candidate_config.sha256").read_text(encoding="utf-8").split()[0] == sha256_bytes(RES / folder / "candidate_config.json")
        gates[rnd] = {"folder": f"results/{folder}", "commit": commit, "outputs_checked": len(man["deterministic_outputs_sha256"]),
                      "outputs_not_matching_manifest": bad, "frozen_config_matches_its_sha256": bool(cfg_ok),
                      "answers_of_test_split_read": man["answers_of_test_split_read"], "test_evaluation_run": man["test_evaluation_run"]}
    status = git("status", "--porcelain").splitlines()
    crlf_only = git("diff", "--ignore-cr-at-eol", "--stat", "--", ".", ":!model/p3", ":!results/P3*") == ""
    outside = [s for s in status if not (s[3:].startswith("model/p3/") or s[3:].startswith("results/P3"))]
    changed_vs_main = [f for f in git("diff", "--name-only", "main...HEAD").splitlines()]
    tests = None
    if run_tests:
        r = subprocess.run([sys.executable, "-m", "pytest", str(ROOT / "model" / "p3" / "tests"), "-q", "-p", "no:cacheprovider"],
                           cwd=ROOT, capture_output=True, text=True)
        tests = {"returncode": r.returncode, "summary": r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]}
    out = {"branch": git("rev-parse", "--abbrev-ref", "HEAD"), "head": git("rev-parse", "--short", "HEAD"),
           "local_branches": git("branch", "--format=%(refname:short) %(objectname:short) %(upstream:short)").splitlines(),
           "gates": gates,
           "working_tree": {"modified_tracked_files_outside_p3": len(outside),
                            "those_differ_from_the_index_only_by_line_endings": bool(crlf_only),
                            "explanation": "P1 / P2 files show as modified because the working tree has CRLF and the index LF; content is identical."},
           "files_changed_relative_to_main": {"count": len(changed_vs_main),
                                              "outside_model_p3_and_results_P3": [f for f in changed_vs_main if not (f.startswith("model/p3/") or f.startswith("results/P3"))]},
           "unit_tests": tests,
           "reproducibility": "Each round was run twice when it was produced and gave identical metric files; this audit re-checks that every "
                              "saved output still matches the hash in its manifest and that every frozen config matches its recorded SHA256."}
    wjson(out, "audit.json")
    return out


# ----------------------------------------------------------------------------- 5. figures
def figures(allm, rp, cost):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25})
    FIG.mkdir(parents=True, exist_ok=True)
    B = allm[allm.split == "B"].set_index("model")
    fam = {"Popularity": "#8a94a0", "Content / knowledge only": "#c9781f", "Collaborative": "#2e9b6b", "Hybrid": "#2a78b5", "Feature-enhanced EASE": "#8e5aa8"}
    show = [("B0_MostPop", "MostPop", "Popularity"), ("Content_Raw", "Feature content raw", "Content / knowledge only"),
            ("Content_Processed", "Feature content processed", "Content / knowledge only"), ("KGPPR_Processed", "KG-PPR processed", "Content / knowledge only"),
            ("Text_Processed", "Text embedding processed", "Content / knowledge only"), ("B1_ItemCF", "Item-CF", "Collaborative"),
            ("ItemKNN_Tuned", "Item-KNN (tuned)", "Collaborative"), ("RP3beta", "RP3beta", "Collaborative"),
            ("SLIM_ElasticNet", "SLIM-ElasticNet", "Collaborative"), ("EASE", "EASE", "Collaborative"),
            ("M0_Hybrid_Raw", "Fixed hybrid raw", "Hybrid"), ("M1_Hybrid_Processed", "Fixed hybrid processed", "Hybrid"),
            ("Ada_ItemCF_Content_Processed", "Adaptive hybrid (tau = 1)", "Hybrid"), ("Ada_ItemCF_KG_Processed", "Adaptive item-CF + KG (tau = 30)", "Hybrid"),
            ("LF2", "LightFM + processed", "Hybrid"), ("FE_EASEmax_Raw", "FE-EASE raw, rho = 0.3", "Feature-enhanced EASE"),
            ("FE_EASEmax_Processed", "FE-EASE processed, rho = 0.3", "Feature-enhanced EASE"), ("FE_EASE_Raw", "FE-EASE raw, rho = 3", "Feature-enhanced EASE"),
            ("FE_EASE_Processed", "FE-EASE processed, rho = 3", "Feature-enhanced EASE")]
    legend = [plt.Rectangle((0, 0), 1, 1, color=c) for c in fam.values()]

    order = show[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 7), sharey=True)
    for a, m in zip(ax, ("NDCG@10", "HR@10")):
        v = [B.loc[k, m] for k, _, _ in order]
        a.barh([n for _, n, _ in order], v, color=[fam[f] for _, _, f in order], edgecolor="white")
        for y, val in enumerate(v):
            a.text(val + max(v) * 0.01, y, f"{val:.4f}", va="center", fontsize=8)
        a.axvline(B.loc["B1_ItemCF", m], color="black", lw=0.8, ls="--")
        a.set_xlim(0, max(v) * 1.14)
        a.set_title(f"{m}, Validation B (n = 2,267); dashed line = item-CF")
        a.grid(axis="y", visible=False)
    fig.legend(legend, list(fam), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig1_overall_model_comparison.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(15.5, 6.4))
    ref = B.loc["B1_ItemCF"]
    zoom = lambda k: B.loc[k, "NDCG@10"] > 0.09 and B.loc[k, "NDCG@10_tail"] < 0.009          # noqa: E731
    off_full = {"Text_Processed": (8, -11), "KGPPR_Processed": (8, 4)}
    off_zoom = {"B1_ItemCF": (-46, -3), "M1_Hybrid_Processed": (8, 5), "M0_Hybrid_Raw": (-88, -4), "EASE": (8, 3), "RP3beta": (-14, -15),
                "ItemKNN_Tuned": (-98, -3), "SLIM_ElasticNet": (8, 4), "Ada_ItemCF_Content_Processed": (8, -12), "LF2": (8, 4),
                "FE_EASEmax_Raw": (8, -4), "FE_EASEmax_Processed": (8, 3), "Ada_ItemCF_KG_Processed": (8, 4)}
    for k, n, f in show:
        x, y = B.loc[k, "NDCG@10"], B.loc[k, "NDCG@10_tail"]
        ax[0].scatter(x, y, s=60, color=fam[f], edgecolor="white", zorder=3)
        if not zoom(k):
            ax[0].annotate(n, (x, y), xytext=off_full.get(k, (8, 3)), textcoords="offset points", fontsize=8)
        else:
            ax[1].scatter(x, y, s=70, color=fam[f], edgecolor="white", zorder=3)
            ax[1].annotate(n, (x, y), xytext=off_zoom.get(k, (8, 3)), textcoords="offset points", fontsize=8)
    for a in ax:
        a.axvline(ref["NDCG@10"] - 0.005, color="gray", ls="--", lw=1)
        a.axhline(ref["NDCG@10_tail"] + 0.005, color="gray", ls="--", lw=1)
        a.set_xlabel("NDCG@10, all answers")
    ax[0].fill_between([ref["NDCG@10"] - 0.005, 0.115], ref["NDCG@10_tail"] + 0.005, 0.021, color="#2e9b6b", alpha=0.10, lw=0)
    ax[0].text(0.1145, 0.0205, "Gate 3 target region", ha="right", va="top", fontsize=8, color="#1d6b49")
    ax[0].add_patch(plt.Rectangle((0.09, 0), 0.0215, 0.009, fill=False, ec="gray", lw=0.8, ls=":"))
    ax[0].text(0.09, 0.0092, "shown enlarged on the right", fontsize=7, color="gray", ha="left")
    ax[0].set_xlim(0.03, 0.115)
    ax[0].set_ylim(-0.0008, 0.021)
    ax[0].set_ylabel("NDCG@10, tail answers (n = 575)")
    ax[0].set_title("Overall vs tail accuracy, Validation B (exploratory)")
    ax[0].legend(legend, list(fam), frameon=False, fontsize=8, loc="center", bbox_to_anchor=(0.50, 0.50))
    ax[1].set_xlim(0.09, 0.1115)
    ax[1].set_ylim(0, 0.009)
    ax[1].text(ref["NDCG@10"] - 0.0049, 0.00875, "item-CF - 0.005 (overall)", fontsize=7, color="gray", va="top")
    ax[1].text(0.0902, ref["NDCG@10_tail"] + 0.0051, "item-CF + 0.005 (tail)", fontsize=7, color="gray")
    ax[1].set_title("Enlarged: collaborative and hybrid models")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_overall_vs_tail.png")
    plt.close(fig)

    d = rp.iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    names = [f"{r['model']}  [{r['round'].split()[0]}]" for _, r in d.iterrows()]
    for a, pre, title in ((ax[0], "", "All answers (n = 2,267)"), (ax[1], "tail_", "Tail answers (n = 575)")):
        x, lo, hi = d[f"{pre}diff_B"], d[f"{pre}ci95_low_B"], d[f"{pre}ci95_high_B"]
        a.errorbar(x, names, xerr=[x - lo, hi - x], fmt="o", color="#1f2933", capsize=3)
        a.axvline(0, color="gray", lw=1)
        a.set_title(title)
        a.grid(axis="y", visible=False)
        a.xaxis.set_major_locator(plt.MaxNLocator(6))
    fig.supxlabel("NDCG@10, processed minus raw, with 95% CI (Validation B; same algorithm and settings on both sides)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_raw_vs_processed.png")
    plt.close(fig)

    c = cost.iloc[::-1]
    off_total = c["feature_preprocessing_seconds"].fillna(0) + c["model_build_seconds"] + c["training_seconds"]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5))
    left = np.zeros(len(c))
    for col, colr, lab in (("feature_preprocessing_seconds", "#c9781f", "feature preprocessing"), ("model_build_seconds", "#2e9b6b", "model build"),
                           ("training_seconds", "#2a78b5", "training")):
        v = c[col].fillna(0).to_numpy()
        ax[0].barh(c["model"], v, left=left, color=colr, label=lab, edgecolor="white")
        left += v
    for y, v in enumerate(off_total):
        ax[0].text(v + off_total.max() * 0.01, y, f"{v:.2f} s", va="center", fontsize=8)
    ax[0].set_xlim(0, off_total.max() * 1.15)
    ax[0].set_title("Offline cost, seconds (one-off)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].barh(c["model"], c["online_inference_ms_mean"], color="#4c5b6b")
    ax[1].plot(c["online_inference_ms_p95"], c["model"], "|", color="#c9781f", ms=12, mew=2, label="p95")
    for y, (v, p) in enumerate(zip(c["online_inference_ms_mean"], c["online_inference_ms_p95"])):
        ax[1].text(max(v, p) + 0.04, y, f"{v:.2f} ms", va="center", fontsize=8)
    ax[1].set_xlim(0, c["online_inference_ms_p95"].max() * 1.25)
    ax[1].set_yticklabels([])
    ax[1].set_title("Online inference per question, ms (bar = mean)")
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cost.png")
    plt.close(fig)


def pipeline_svg():
    W, H, h = 1250, 560, 74
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         label(24, 30, "P3 recommendation pipeline: offline build and online request (final candidate models)", 17),
         label(24, 62, "OFFLINE: once, from data before the split date only", 12, 600, MUTED),
         label(660, 62, "ONLINE: one question = one user's liked wines + about 900 candidate wines", 12, 600, MUTED),
         box(24, 80, 200, h, "data", "P1 history.csv", ["57,696 likes", "10,024 users x 1,007 wines"]),
         box(24, 176, 200, h, "data", "P1 wines.csv", ["raw wine attributes"]),
         box(24, 368, 200, h, "data", "P1 catalog.csv", ["911 wines, HistoryLikes", "head / tail group"]),
         box(250, 176, 180, h, "offline", "P2 features X", ["raw 1,476-d", "processed 1,403-d"]),
         box(456, 80, 180, h, "offline", "Item-CF matrix S", ["cosine of like columns"]),
         box(456, 176, 180, h, "offline", "EASE matrix B", ["inverse of R'R + 300 I", "FE-EASE: + eta X X'"]),
         box(456, 368, 180, h, "offline", "Popularity", ["log(1 + HistoryLikes)"]),
         box(660, 80, 250, h, "branch", "Collaborative score", ["item-CF: mean S[j, i] over liked j", "EASE / FE-EASE: sum B[j, i]"]),
         box(660, 272, 250, h, "branch", "Content score", ["profile = L2(mean x over liked)", "cosine(profile, candidate x)"]),
         box(660, 368, 250, h, "branch", "Popularity score", ["same for every user"]),
         box(936, 224, 150, h, "fuse", "Fixed hybrid only", ["min-max per question", "0.2 C + 0.6 F + 0.2 P"]),
         box(1100, 224, 130, h, "out", "Full ranking", ["score desc.", "ties: WineID*"]),
         arrow(224, 110, 454, 110), arrow(224, 126, 520, 174), arrow(224, 213, 248, 213), arrow(224, 405, 454, 405),
         arrow(430, 205, 454, 205, dashed=True), arrow(380, 250, 658, 300),
         arrow(636, 117, 658, 117), arrow(636, 195, 658, 135), arrow(636, 405, 658, 405),
         arrow(910, 117, 1098, 240), arrow(910, 309, 934, 275), arrow(910, 405, 934, 290), arrow(1086, 261, 1098, 261),
         box(660, 470, 570, 70, "eval", "Evaluation (separate module; only place that reads answers)",
             ["rank of the answer in the full ranking", "HR@10, NDCG@10, MRR; head / tail by the answer's PopGroup"]),
         arrow(1165, 298, 1165, 468, dashed=True),
         label(24, 470, "Candidates = catalog minus the question's exclude list.", 12, 400, MUTED),
         label(24, 488, "exclude is used only as a mask, never as a preference signal.", 12, 400, MUTED),
         label(24, 512, "Dashed arrow from X to B: feature-enhanced EASE only.", 12, 400, MUTED),
         label(24, 536, "* provisional tie rule until P4 publishes the shared evaluator.", 12, 400, MUTED), "</svg>"]
    (OUT / "final_pipeline.svg").write_text("\n".join(p) + "\n", encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tests", action="store_true")
    ap.add_argument("--tmp", default=None, help="directory for the temporary ranking files (default: system temp)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    allm, rp = consolidate()
    cost = costs()
    cand = candidates(allm)
    exp = check_export(args.tmp)
    figures(allm, rp, cost)
    pipeline_svg()
    aud = audit(args.run_tests)
    pd.set_option("display.width", 250)
    print(rp[["round", "model", "diff_B", "ci95_low_B", "ci95_high_B", "tail_diff_B", "diff_A", "B_ci_excludes_0", "same_sign_on_A_and_B"]]
          .to_string(index=False, float_format="%.4f"))
    print(cost.drop(columns=["source", "note"]).to_string(index=False, float_format="%.3f"))
    print("export check:", [(r["model"], r["all_checks_pass"], round(r["bytes"] / 1e6, 1)) for r in exp])
    print("audit:", {k: (v["outputs_not_matching_manifest"], v["frozen_config_matches_its_sha256"]) for k, v in aud["gates"].items()},
          aud["working_tree"], aud["files_changed_relative_to_main"]["outside_model_p3_and_results_P3"], aud["unit_tests"])
    print("candidates:", list(cand["models"]))


if __name__ == "__main__":
    main()

"""Run Validation A (tuning) and Validation B (reporting) for P4 class-taught baselines.

Strictly follows the team's anti-leakage protocol:
- Trains ONLY on history.csv (2012-2019, Liked==1).
- Tunes hyperparameters ONLY on Validation A (odd question IDs).
- Reports exploratory comparison on Validation B (even question IDs), matching P3.
- Never touches test_questions.jsonl or test_answers.jsonl (enforced by guard.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate
import hybrid
import p3data
import p4_baselines

OUT_DIR = ROOT / "results" / "P4"


def eval_scores(S, bundle, ans_col, rows):
    """Compute full metrics on selected rows using P3's exact tie-breaking convention."""
    ranks = evaluate.ranks_from_scores(S, bundle.valid, ans_col, rows)
    metrics = evaluate.summarize(ranks)
    masks = evaluate.slice_masks(bundle, ans_col)
    head_rows = rows & masks["head items"]
    tail_rows = rows & masks["tail items"]
    head_ranks = evaluate.ranks_from_scores(S, bundle.valid, ans_col, head_rows)
    tail_ranks = evaluate.ranks_from_scores(S, bundle.valid, ans_col, tail_rows)

    # Top-10 exposure stats (Coverage@10, TailShare@10)
    idx = np.flatnonzero(rows)
    top_cols = np.empty((len(idx), evaluate.K), dtype=int)
    for k, i in enumerate(idx):
        v = bundle.valid[i]
        v_cols = np.flatnonzero(v)
        order = hybrid.rank_order(S[i, v_cols], bundle.items[v_cols])
        top_cols[k] = v_cols[order[: evaluate.K]]

    cov = float(len(np.unique(top_cols)) / len(bundle.items))
    tail_share = float(bundle.is_tail[top_cols].mean())
    tail_hits = int((tail_ranks <= evaluate.K).sum())

    return {
        "HR@10": metrics["HR@10"],
        "NDCG@10": metrics["NDCG@10"],
        "MRR": metrics["MRR"],
        "NDCG@10_head": evaluate.summarize(head_ranks)["NDCG@10"],
        "NDCG@10_tail": evaluate.summarize(tail_ranks)["NDCG@10"],
        "tail_hits": tail_hits,
        "Coverage@10": cov,
        "TailShare@10": tail_share,
    }


def summarize_seeds(seed_metrics):
    keys = list(seed_metrics[0].keys())
    mean = {k: float(np.mean([m[k] for m in seed_metrics])) for k in keys}
    std = {k: float(np.std([m[k] for m in seed_metrics], ddof=1)) if len(seed_metrics) > 1 else 0.0 for k in keys}
    return mean, std


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    history = p3data.load_history()
    bundle = p3data.load_bundle("val")
    ans_A = evaluate.load_val_answer_cols(bundle, half="A")
    ans_all = evaluate.load_val_answer_cols(bundle, half=None)
    rows_A = bundle.half == "A"
    rows_B = bundle.half == "B"

    records = []
    tuning_logs = {}

    # 1. Random (5 seeds, no hyperparameters)
    print("[1/4] Evaluating Random (5 seeds)...")
    rand_A, rand_B, rand_costs = [], [], []
    for seed in range(5):
        S, cost = p4_baselines.score_random(bundle, seed=seed)
        rand_A.append(eval_scores(S, bundle, ans_A, rows_A))
        rand_B.append(eval_scores(S, bundle, ans_all, rows_B))
        rand_costs.append(cost)
    mA, sA = summarize_seeds(rand_A)
    mB, sB = summarize_seeds(rand_B)
    records.append({
        "model": "Random",
        "family": "Non-personalized lower bound",
        "setting": "uniform random (5 seeds)",
        "n_seeds": 5,
        "valA_NDCG@10": mA["NDCG@10"],
        **{f"valB_{k}": mB[k] for k in mB},
        "valB_HR@10_std": sB["HR@10"],
        "valB_NDCG@10_std": sB["NDCG@10"],
        "build_sec": float(np.mean([c["build_sec"] for c in rand_costs])),
        "infer_ms_per_q": float(np.mean([c["infer_ms_per_q"] for c in rand_costs])),
    })

    # 2. UserCF (tune top_k & shrink on Validation A)
    print("[2/4] Tuning UserCF on Validation A...")
    usercf_grid = []
    best_ucf = None
    for top_k in (20, 50, 100, 200, None):
        for shrink in (0.0, 10.0):
            S, cost = p4_baselines.fit_score_usercf(history, bundle, top_k=top_k, shrink=shrink)
            mA = eval_scores(S, bundle, ans_A, rows_A)
            entry = {"top_k": top_k, "shrink": shrink, "valA_NDCG@10": mA["NDCG@10"], "valA_HR@10": mA["HR@10"]}
            usercf_grid.append(entry)
            if best_ucf is None or mA["NDCG@10"] > best_ucf[0]:
                best_ucf = (mA["NDCG@10"], top_k, shrink, S, cost)
    tuning_logs["UserCF"] = usercf_grid
    _, best_k, best_sh, S_ucf, cost_ucf = best_ucf
    mB_ucf = eval_scores(S_ucf, bundle, ans_all, rows_B)
    records.append({
        "model": "UserCF",
        "family": "Neighborhood CF (User-based)",
        "setting": f"cosine, top_k={best_k}, shrink={best_sh}",
        "n_seeds": 1,
        "valA_NDCG@10": best_ucf[0],
        **{f"valB_{k}": mB_ucf[k] for k in mB_ucf},
        "valB_HR@10_std": 0.0,
        "valB_NDCG@10_std": 0.0,
        "build_sec": cost_ucf["build_sec"],
        "infer_ms_per_q": cost_ucf["infer_ms_per_q"],
    })
    print(f"    Best UserCF on A: top_k={best_k}, shrink={best_sh} -> Val B NDCG@10={mB_ucf['NDCG@10']:.4f}")

    # 3. PureSVD (tune n_factors on Validation A)
    print("[3/4] Tuning PureSVD on Validation A...")
    svd_grid = []
    best_svd = None
    for d in (8, 16, 32, 64, 128):
        S, cost = p4_baselines.fit_score_puresvd(history, bundle, n_factors=d, seed=0)
        mA = eval_scores(S, bundle, ans_A, rows_A)
        svd_grid.append({"n_factors": d, "valA_NDCG@10": mA["NDCG@10"], "valA_HR@10": mA["HR@10"]})
        if best_svd is None or mA["NDCG@10"] > best_svd[0]:
            best_svd = (mA["NDCG@10"], d, S, cost)
    tuning_logs["PureSVD"] = svd_grid
    _, best_d, S_svd, cost_svd = best_svd
    mB_svd = eval_scores(S_svd, bundle, ans_all, rows_B)
    records.append({
        "model": "PureSVD",
        "family": "Matrix Factorization (Spectral SVD)",
        "setting": f"TruncatedSVD, d={best_d}",
        "n_seeds": 1,
        "valA_NDCG@10": best_svd[0],
        **{f"valB_{k}": mB_svd[k] for k in mB_svd},
        "valB_HR@10_std": 0.0,
        "valB_NDCG@10_std": 0.0,
        "build_sec": cost_svd["build_sec"],
        "infer_ms_per_q": cost_svd["infer_ms_per_q"],
    })
    print(f"    Best PureSVD on A: d={best_d} -> Val B NDCG@10={mB_svd['NDCG@10']:.4f}")

    # 4. BPR-MF (tune on Validation A with seed=0, then evaluate 3 seeds on Validation B)
    print("[4/4] Tuning BPR-MF on Validation A...")
    bpr_grid = []
    best_bpr = None
    for d in (32, 64):
        for reg in (0.005, 0.02):
            for n_epochs in (25, 50):
                S, cost = p4_baselines.fit_score_bpr_mf(
                    history, bundle, n_factors=d, lr=0.05, reg=reg, n_epochs=n_epochs, batch_size=1024, seed=0
                )
                mA = eval_scores(S, bundle, ans_A, rows_A)
                bpr_grid.append({
                    "n_factors": d, "reg": reg, "n_epochs": n_epochs,
                    "valA_NDCG@10": mA["NDCG@10"], "valA_HR@10": mA["HR@10"],
                })
                if best_bpr is None or mA["NDCG@10"] > best_bpr[0]:
                    best_bpr = (mA["NDCG@10"], d, reg, n_epochs)
    tuning_logs["BPR_MF"] = bpr_grid
    _, best_d, best_reg, best_ep = best_bpr
    print(f"    Best BPR-MF on A: d={best_d}, reg={best_reg}, epochs={best_ep}; running 3 seeds...")
    bpr_A, bpr_B, bpr_costs = [], [], []
    for seed in (0, 1, 2):
        S, cost = p4_baselines.fit_score_bpr_mf(
            history, bundle, n_factors=best_d, lr=0.05, reg=best_reg, n_epochs=best_ep, batch_size=1024, seed=seed
        )
        bpr_A.append(eval_scores(S, bundle, ans_A, rows_A))
        bpr_B.append(eval_scores(S, bundle, ans_all, rows_B))
        bpr_costs.append(cost)
    mA_bpr, _ = summarize_seeds(bpr_A)
    mB_bpr, sB_bpr = summarize_seeds(bpr_B)
    records.append({
        "model": "BPR_MF",
        "family": "Matrix Factorization (Pairwise BPR)",
        "setting": f"d={best_d}, lr=0.05, reg={best_reg}, epochs={best_ep} (3 seeds)",
        "n_seeds": 3,
        "valA_NDCG@10": mA_bpr["NDCG@10"],
        **{f"valB_{k}": mB_bpr[k] for k in mB_bpr},
        "valB_HR@10_std": sB_bpr["HR@10"],
        "valB_NDCG@10_std": sB_bpr["NDCG@10"],
        "build_sec": float(np.mean([c["build_sec"] for c in bpr_costs])),
        "infer_ms_per_q": float(np.mean([c["infer_ms_per_q"] for c in bpr_costs])),
    })
    print(f"    BPR-MF Val B NDCG@10={mB_bpr['NDCG@10']:.4f} ± {sB_bpr['NDCG@10']:.4f}")

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "p4_baselines_validation.csv", index=False)
    with open(OUT_DIR / "p4_baselines_summary.json", "w", encoding="utf-8") as f:
        json.dump({"records": records, "tuning_logs": tuning_logs}, f, indent=2)

    print("\n=== P4 New Baselines (Validation B, n=2,267) ===")
    cols = [
        "model", "valB_HR@10", "valB_NDCG@10", "valB_MRR",
        "valB_NDCG@10_head", "valB_NDCG@10_tail", "valB_tail_hits",
        "valB_Coverage@10", "build_sec", "infer_ms_per_q",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()

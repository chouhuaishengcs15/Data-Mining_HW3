"""P4 End-to-End Evaluation Suite Runner (P4 Baselines + P3 Candidates).

Strict anti-leakage 2-stage architecture:
- Stage 1 (Ranking Generation & Verification, NO ground-truth answers loaded):
  Generates canonical rankings (1e-9 quantized tie-breaking via `p4_check.py`) for
  all locked models (P4 baselines + P3 candidates), verifies every ranking with
  `p4_check.check_ranking_records`, and logs build & inference cost.
- Stage 2 (Evaluation in isolated subprocess via `p4_evaluate.py`):
  Reads only the verified ranking files + P1 answers, computes all metrics, slices,
  multi-seed mean ± std (for BPR_MF), paired bootstrap 95% CI, and Holm-Bonferroni
  corrections, writing all deliverables for P5 and I1 into `results/P4/<tag>/`.

Usage:
  # Safe Validation dry-run (default; NEVER touches test split)
  python model/run_p4.py --split val --val-half B

  # Formal ONE-TIME Test Set evaluation (only after all models & settings are locked)
  python model/run_p4.py --split test --allow-test
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "data"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p3data  # noqa: E402
import p4_baselines  # noqa: E402
import p4_check  # noqa: E402
import recommend  # noqa: E402

# Locked P4 baseline hyperparameters (selected strictly on Validation A)
LOCKED_USERCF = {"top_k": 200, "shrink": 0.0}
LOCKED_BPR_MF = {"n_factors": 64, "lr": 0.05, "reg": 0.02, "n_epochs": 50, "batch_size": 1024}
BPR_SEEDS = (0, 1, 2)

# All 11 P3 frozen candidates
P3_MODELS = [
    "MostPop",
    "ItemCF",
    "Content_Raw",
    "Content_Processed",
    "FixedHybrid_Raw",
    "FixedHybrid_Processed",
    "EASE",
    "FE_EASEmax_Raw",
    "FE_EASEmax_Processed",
    "FE_EASE_Raw",
    "FE_EASE_Processed",
]

# Models that depend on P2 offline feature build (0.47s reported by P2/P3)
USES_P2_FEATURES = {
    "Content_Raw",
    "Content_Processed",
    "FixedHybrid_Raw",
    "FixedHybrid_Processed",
    "FE_EASEmax_Raw",
    "FE_EASEmax_Processed",
    "FE_EASE_Raw",
    "FE_EASE_Processed",
}
P2_FEATURE_BUILD_SEC = 0.47

# Planned pairwise comparisons (Data processing controlled + Main vs Baselines)
PLANNED_PAIRS = [
    # 1. Strict controlled comparisons: Processed vs Raw (same model)
    ("Content_Processed", "Content_Raw"),
    ("FixedHybrid_Processed", "FixedHybrid_Raw"),
    ("FE_EASEmax_Processed", "FE_EASEmax_Raw"),
    ("FE_EASE_Processed", "FE_EASE_Raw"),
    # 2. Personalized baselines vs MostPop
    ("UserCF", "MostPop"),
    ("BPR_MF_s0", "MostPop"),
    ("ItemCF", "MostPop"),
    # 3. Main candidates vs P4/P3 baselines
    ("ItemCF", "UserCF"),
    ("ItemCF", "BPR_MF_s0"),
    ("EASE", "ItemCF"),
    ("FE_EASEmax_Processed", "MostPop"),
    ("FE_EASEmax_Processed", "UserCF"),
    ("FE_EASEmax_Processed", "BPR_MF_s0"),
    ("FE_EASEmax_Processed", "ItemCF"),
    ("FixedHybrid_Processed", "ItemCF"),
    ("FE_EASE_Raw", "ItemCF"),
]


def generate_p3_ranking(model_name, questions, specs, out_path):
    """Score all questions with a frozen P3 candidate and write canonical rankings."""
    # Warm/time build (note: shared offline structures are cached in recommend._shared;
    # we measure build wall time and inference wall time cleanly)
    t0 = time.perf_counter()
    rec = recommend.build(model_name)
    build_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    records = []
    for q in questions:
        cands = np.asarray(q["candidates"], dtype=np.int64)
        scores = rec.scores(q["history"], cands)
        ranked_ids, _ = p4_check.rank_candidates(scores, cands)
        records.append({
            "question_id": q["question_id"],
            "user_id": int(q["user_id"]),
            "model": model_name,
            "n_candidates": int(len(ranked_ids)),
            "ranked_wine_ids": ranked_ids.tolist(),
        })
    infer_sec = time.perf_counter() - t1

    p4_check.check_ranking_records(records, specs, model_name=model_name)
    p4_check.write_rankings_jsonl_gz(out_path, records)

    return {
        "model": model_name,
        "source": "P3",
        "setting": rec.setting,
        "uses_p2_features": model_name in USES_P2_FEATURES,
        "p2_prep_sec": P2_FEATURE_BUILD_SEC if model_name in USES_P2_FEATURES else 0.0,
        "model_build_sec": build_sec,
        "total_offline_sec": build_sec + (P2_FEATURE_BUILD_SEC if model_name in USES_P2_FEATURES else 0.0),
        "infer_sec": infer_sec,
        "infer_ms_per_q": infer_sec * 1000.0 / len(questions),
        "n_questions": len(questions),
    }


def generate_p4_baselines(history, bundle, questions, specs, rank_dir, split):
    """Generate and verify canonical rankings for locked P4 baselines (UserCF + BPR_MF 3 seeds)."""
    ranking_paths = []
    cost_rows = []

    # 1. UserCF
    print("  [P4] Generating UserCF rankings...")
    S_ucf, cost_ucf = p4_baselines.fit_score_usercf(history, bundle, **LOCKED_USERCF)
    recs_ucf = p4_check.build_ranking_records("UserCF", questions, S_ucf, bundle.items)
    p4_check.check_ranking_records(recs_ucf, specs, model_name="UserCF")
    p_ucf = rank_dir / f"rankings_{split}_UserCF.jsonl.gz"
    p4_check.write_rankings_jsonl_gz(p_ucf, recs_ucf)
    ranking_paths.append(p_ucf)
    cost_rows.append({
        "model": "UserCF",
        "source": "P4",
        "setting": f"cosine, top_k={LOCKED_USERCF['top_k']}, shrink={LOCKED_USERCF['shrink']}",
        "uses_p2_features": False,
        "p2_prep_sec": 0.0,
        "model_build_sec": cost_ucf["build_sec"],
        "total_offline_sec": cost_ucf["build_sec"],
        "infer_sec": cost_ucf["infer_sec"],
        "infer_ms_per_q": cost_ucf["infer_ms_per_q"],
        "n_questions": len(questions),
    })

    # 2. BPR-MF (3 seeds)
    for seed in BPR_SEEDS:
        mname = f"BPR_MF_s{seed}"
        print(f"  [P4] Generating {mname} rankings...")
        S_bpr, cost_bpr = p4_baselines.fit_score_bpr_mf(history, bundle, seed=seed, **LOCKED_BPR_MF)
        recs_bpr = p4_check.build_ranking_records(mname, questions, S_bpr, bundle.items)
        p4_check.check_ranking_records(recs_bpr, specs, model_name=mname)
        p_bpr = rank_dir / f"rankings_{split}_{mname}.jsonl.gz"
        p4_check.write_rankings_jsonl_gz(p_bpr, recs_bpr)
        ranking_paths.append(p_bpr)
        cost_rows.append({
            "model": mname,
            "source": "P4",
            "setting": f"d={LOCKED_BPR_MF['n_factors']}, lr={LOCKED_BPR_MF['lr']}, reg={LOCKED_BPR_MF['reg']}, epochs={LOCKED_BPR_MF['n_epochs']}, seed={seed}",
            "uses_p2_features": False,
            "p2_prep_sec": 0.0,
            "model_build_sec": cost_bpr["build_sec"],
            "total_offline_sec": cost_bpr["build_sec"],
            "infer_sec": cost_bpr["infer_sec"],
            "infer_ms_per_q": cost_bpr["infer_ms_per_q"],
            "n_questions": len(questions),
        })

    return ranking_paths, cost_rows


def aggregate_bpr_multiseed(out_dir, tag):
    """Add an aggregated BPR_MF (3-seed mean ± std) summary JSON/CSV alongside per-seed rows."""
    main_path = out_dir / f"main_results_{tag}.csv"
    df = pd.read_csv(main_path)
    bpr_rows = df[df["model"].str.startswith("BPR_MF_s")]
    if len(bpr_rows) < 2:
        return
    num_cols = [c for c in df.columns if c != "model"]
    mean_vals = {c: float(bpr_rows[c].mean()) for c in num_cols}
    std_vals = {f"{c}_std": float(bpr_rows[c].std(ddof=1)) for c in ("HR@10", "NDCG@10", "MRR", "NDCG@10_head", "NDCG@10_tail", "Coverage@10")}
    summary = {"model": "BPR_MF (3-seed mean)", "n_seeds": int(len(bpr_rows)), **mean_vals, **std_vals}
    with open(out_dir / f"bpr_mf_multiseed_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Also append a clean aggregated BPR_MF row into main_results_<tag>.csv (with std columns)
    df["HR@10_std"] = 0.0
    df["NDCG@10_std"] = 0.0
    agg_row = {
        "model": "BPR_MF",
        **mean_vals,
        "HR@10_std": std_vals["HR@10_std"],
        "NDCG@10_std": std_vals["NDCG@10_std"],
    }
    agg_row["n"] = int(round(agg_row["n"]))
    agg_row["tail_questions"] = int(round(agg_row["tail_questions"]))
    df = pd.concat([df, pd.DataFrame([agg_row])], ignore_index=True)
    df.to_csv(main_path, index=False)


def main():
    ap = argparse.ArgumentParser(description="Run full P4 + P3 evaluation suite.")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--val-half", choices=["A", "B", "all"], default="B")
    ap.add_argument("--allow-test", action="store_true",
                    help="Required when --split test (formal one-time evaluation)")
    ap.add_argument("--save-rankings-dir", default=None,
                    help="Where to write rankings_*.jsonl.gz (default: /tmp/p4_rankings_<split>)")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        raise PermissionError("Refusing to run test split without --allow-test.")

    tag = f"val_{args.val_half}" if args.split == "val" else "test"
    out_dir = ROOT / "results" / "P4" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rank_dir = Path(args.save_rankings_dir) if args.save_rankings_dir else Path(f"/tmp/p4_rankings_{args.split}")
    rank_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Stage 1: Generating & Verifying Rankings ({args.split}) ===")
    history = p3data.load_history()
    bundle = p3data.load_bundle(args.split, allow_test_questions=(args.split == "test"))
    questions = p3data.load_questions(args.split)
    specs = p4_check.load_question_specs(args.split)

    ranking_paths, cost_rows = generate_p4_baselines(history, bundle, questions, specs, rank_dir, args.split)

    for m in P3_MODELS:
        print(f"  [P3] Generating {m} rankings...")
        out_p = rank_dir / f"rankings_{args.split}_{m}.jsonl.gz"
        cost = generate_p3_ranking(m, questions, specs, out_p)
        ranking_paths.append(out_p)
        cost_rows.append(cost)

    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(out_dir / f"cost_summary_{tag}.csv", index=False)
    print(f"Stage 1 complete: {len(ranking_paths)} ranking files verified by p4_check.py.")

    print(f"\n=== Stage 2: Isolated Evaluation via p4_evaluate.py ({tag}) ===")
    cmd = [
        sys.executable,
        str(HERE / "p4_evaluate.py"),
        "--split", args.split,
        "--val-half", args.val_half,
        "--out", str(out_dir),
        "--rankings", *[str(p) for p in ranking_paths],
        "--compare", *[f"{a}:{b}" for a, b in PLANNED_PAIRS],
    ]
    if args.split == "test" and args.allow_test:
        cmd.append("--allow-test")

    subprocess.run(cmd, check=True)
    aggregate_bpr_multiseed(out_dir, tag)
    print(f"\nAll P4 suite outputs written to: {out_dir}")


if __name__ == "__main__":
    main()

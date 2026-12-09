"""P4 Shared Metrics & Statistical Evaluation Module for Data-Mining HW3 (Team 3).

Purely responsible for:
1. Loading ground-truth answers with an explicit Test Set guard (`allow_test=False` by default).
2. Computing standardized ranking metrics (`HR@10`, `NDCG@10`, `MRR`, `MRR@10`)
   and Top-10 exposure proxies (`Coverage@10`, `TailShare@10`) across slices
   (`overall`, `head items`, `tail items`, `history 3-4 / 5-6 / 7-9 / 10+`).
3. Statistical uncertainty: Paired Bootstrap (2,000 resamples, seed=0, 95% CI,
   two-sided p-value) + Holm-Bonferroni multiple-comparison correction.
4. Exporting standard evaluation artifacts for P5 and I1 (`main_results`,
   `slice_results`, `pairwise_stats`, `per_question`).

Ranking format, canonical tie-breaking, and candidate-set integrity checks live in
`model/p4_check.py` (which never reads ground-truth answers).

CLI usage examples:
  # Evaluate validation ranking files (Validation B by default)
  python model/p4_evaluate.py --split val --rankings /tmp/p4_eval_check/rankings_val_*.jsonl.gz --out /tmp/p4_eval_out

  # Evaluate locked test ranking files (ONLY ONCE after all settings are frozen!)
  python model/p4_evaluate.py --split test --allow-test --rankings <dir>/rankings_test_*.jsonl.gz --out results/P4/eval_test
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "data"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p4_check  # noqa: E402
from load_data import load_answers  # noqa: E402

K = 10
DEFAULT_N_BOOT = 2000
DEFAULT_BOOT_SEED = 0
HIST_BUCKETS = {
    "history 3-4": (3, 4),
    "history 5-6": (5, 6),
    "history 7-9": (7, 9),
    "history 10+": (10, 10 ** 9),
}


def load_eval_context(split="val", allow_test=False):
    """Load question specs (via p4_check) plus ground-truth answers with Test Set guard."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError(
            "Test evaluation is locked! Pass allow_test=True (CLI: --allow-test) "
            "ONLY ONCE after all models and hyperparameters are frozen."
        )

    ctx = p4_check.load_question_specs(split)
    answers = load_answers(split)
    ans_ids = np.array([int(answers[qid]) for qid in ctx["qids"]], dtype=np.int64)
    ans_is_tail = np.array([bool(ctx["is_tail_map"][int(a)]) for a in ans_ids], dtype=bool)

    for qid, a, cs in zip(ctx["qids"], ans_ids, ctx["cand_sets"]):
        if int(a) not in cs:
            raise ValueError(f"{qid}: ground-truth answer {a} is not in candidates")

    ctx["ans_ids"] = ans_ids
    ctx["ans_is_tail"] = ans_is_tail
    return ctx


def extract_ranks_and_topk(records, ctx, model_name=None):
    """Verify records via p4_check, then extract 1-based answer ranks and Top-K lists."""
    inferred_name, _ = p4_check.check_ranking_records(records, ctx, model_name=model_name)
    ranks = np.empty(ctx["n"], dtype=np.int64)
    top_k_lists = []
    for i, rec in enumerate(records):
        ranked = rec["ranked_wine_ids"]
        ranks[i] = ranked.index(int(ctx["ans_ids"][i])) + 1
        top_k_lists.append(ranked[:K])
    return inferred_name, ranks, top_k_lists


def per_question_metrics(ranks):
    """Compute per-question HR@10, NDCG@10, MRR (full), and MRR@10."""
    r = np.asarray(ranks, dtype=np.float64)
    hit = r <= K
    return {
        "HR@10": hit.astype(np.float64),
        "NDCG@10": np.where(hit, 1.0 / np.log2(r + 1.0), 0.0),
        "MRR": 1.0 / r,
        "MRR@10": np.where(hit, 1.0 / r, 0.0),
    }


def slice_masks(ctx, subset_mask=None):
    """Return boolean masks for overall, head/tail, and history-length slices."""
    base = np.ones(ctx["n"], dtype=bool) if subset_mask is None else np.asarray(subset_mask, dtype=bool)
    masks = {
        "overall": base.copy(),
        "head items": base & (~ctx["ans_is_tail"]),
        "tail items": base & ctx["ans_is_tail"],
    }
    for name, (lo, hi) in HIST_BUCKETS.items():
        masks[name] = base & (ctx["hlen"] >= lo) & (ctx["hlen"] <= hi)
    return masks


def summarize_subset(ranks, top_k_lists, ctx, mask):
    """Aggregate accuracy and Top-10 exposure metrics over a boolean question mask."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"n": 0}
    pq = per_question_metrics(ranks[idx])
    top_wines = [w for i in idx for w in top_k_lists[i]]
    cov = len(set(top_wines)) / ctx["n_catalog"]
    tail_share = float(np.mean([ctx["is_tail_map"][w] for w in top_wines]))
    return {
        "n": int(len(idx)),
        "HR@10": float(pq["HR@10"].mean()),
        "NDCG@10": float(pq["NDCG@10"].mean()),
        "MRR": float(pq["MRR"].mean()),
        "MRR@10": float(pq["MRR@10"].mean()),
        "hits@10": int((ranks[idx] <= K).sum()),
        "Coverage@10": float(cov),
        "TailShare@10": float(tail_share),
    }


def evaluate_model(records, ctx, subset_mask=None, model_name=None):
    """Evaluate one model across all slices and return (summary_row, slice_rows, per_q_df)."""
    name, ranks, top_k_lists = extract_ranks_and_topk(records, ctx, model_name=model_name)
    masks = slice_masks(ctx, subset_mask=subset_mask)

    slice_rows = []
    slice_map = {}
    for sname, smask in masks.items():
        stats = summarize_subset(ranks, top_k_lists, ctx, smask)
        slice_map[sname] = stats
        slice_rows.append({"model": name, "slice": sname, **stats})

    ov = slice_map["overall"]
    hd = slice_map["head items"]
    tl = slice_map["tail items"]
    summary_row = {
        "model": name,
        "n": ov["n"],
        "HR@10": ov["HR@10"],
        "NDCG@10": ov["NDCG@10"],
        "MRR": ov["MRR"],
        "MRR@10": ov["MRR@10"],
        "NDCG@10_head": hd["NDCG@10"],
        "NDCG@10_tail": tl["NDCG@10"],
        "tail_hits": tl["hits@10"],
        "tail_questions": tl["n"],
        "Coverage@10": ov["Coverage@10"],
        "TailShare@10": ov["TailShare@10"],
    }

    idx = np.flatnonzero(masks["overall"])
    pq = per_question_metrics(ranks[idx])
    per_q_df = pd.DataFrame({
        "question_id": [ctx["qids"][i] for i in idx],
        "user_id": ctx["user_ids"][idx],
        "model": name,
        "answer_wine_id": ctx["ans_ids"][idx],
        "answer_is_tail": ctx["ans_is_tail"][idx],
        "history_len": ctx["hlen"][idx],
        "rank": ranks[idx],
        "HR@10": pq["HR@10"],
        "NDCG@10": pq["NDCG@10"],
        "MRR": pq["MRR"],
        "top10_wine_ids": [",".join(str(w) for w in top_k_lists[i]) for i in idx],
    })

    return summary_row, slice_rows, per_q_df


def paired_bootstrap(x, y, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_BOOT_SEED):
    """Paired bootstrap of mean(x - y) with 95% percentile CI and two-sided p-value."""
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError("x and y must be non-empty 1D arrays of equal length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_pos = float((boots <= 0.0).mean())
    p_neg = float((boots >= 0.0).mean())
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "diff": float(d.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_boot": p_two,
        "n": int(len(d)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def holm_bonferroni(p_values, alpha=0.05):
    """Apply Holm-Bonferroni step-down correction to a list of p-values."""
    m = len(p_values)
    if m == 0:
        return [], []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        val = (m - rank_idx) * p[orig_idx]
        running_max = max(running_max, val)
        adj_sorted[rank_idx] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj.tolist(), (adj < alpha).tolist()


def run_pairwise_comparisons(per_q_by_model, pairs, metric="NDCG@10", n_boot=DEFAULT_N_BOOT, seed=DEFAULT_BOOT_SEED):
    """Run paired bootstrap on specified (model_a, model_b) pairs with Holm correction."""
    rows = []
    for a, b in pairs:
        if a not in per_q_by_model or b not in per_q_by_model:
            continue
        df_a = per_q_by_model[a]
        df_b = per_q_by_model[b]
        if not (df_a["question_id"].to_numpy() == df_b["question_id"].to_numpy()).all():
            raise ValueError(f"Question IDs misaligned between {a} and {b}")
        res = paired_bootstrap(df_a[metric].to_numpy(), df_b[metric].to_numpy(), n_boot=n_boot, seed=seed)
        rows.append({
            "model_a": a,
            "model_b": b,
            "metric": metric,
            **res,
            "ci_excludes_0": bool(res["ci95_low"] > 0.0 or res["ci95_high"] < 0.0),
        })
    if rows:
        p_adj, sig = holm_bonferroni([r["p_boot"] for r in rows])
        for r, pa, sg in zip(rows, p_adj, sig):
            r["p_holm"] = float(pa)
            r["sig_holm_0.05"] = bool(sg)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="P4 unified metrics & statistical evaluator.")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--val-half", choices=["A", "B", "all"], default="B",
                    help="Which validation half to report (default: B to match P3; ignored for test)")
    ap.add_argument("--allow-test", action="store_true",
                    help="Explicitly unlock test set evaluation (use ONLY ONCE after locking all models)")
    ap.add_argument("--rankings", nargs="+", required=True,
                    help="One or more rankings_<split>_<model>.jsonl.gz files")
    ap.add_argument("--compare", nargs="*", default=[],
                    help="Optional pairwise comparisons as ModelA:ModelB")
    ap.add_argument("--out", required=True, help="Output directory for CSV evaluation artifacts")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED)
    args = ap.parse_args()

    ctx = load_eval_context(split=args.split, allow_test=args.allow_test)
    if args.split == "val" and args.val_half in ("A", "B"):
        subset_mask = ctx["half"] == args.val_half
        tag = f"val_{args.val_half}"
    else:
        subset_mask = np.ones(ctx["n"], dtype=bool)
        tag = args.split

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows, all_slice_rows, per_q_list = [], [], []
    per_q_by_model = {}

    for rpath in args.rankings:
        recs = p4_check.load_rankings_jsonl_gz(rpath)
        srow, srows, pq_df = evaluate_model(recs, ctx, subset_mask=subset_mask)
        summary_rows.append(srow)
        all_slice_rows.extend(srows)
        per_q_list.append(pq_df)
        per_q_by_model[srow["model"]] = pq_df

    summary_df = pd.DataFrame(summary_rows)
    slice_df = pd.DataFrame(all_slice_rows)
    per_q_all = pd.concat(per_q_list, ignore_index=True)

    summary_df.to_csv(out_dir / f"main_results_{tag}.csv", index=False)
    slice_df.to_csv(out_dir / f"slice_results_{tag}.csv", index=False)
    per_q_all.to_csv(out_dir / f"per_question_{tag}.csv.gz", index=False, compression="gzip")

    pairs = []
    for spec in args.compare:
        if ":" not in spec:
            raise ValueError(f"--compare entries must be ModelA:ModelB, got {spec!r}")
        a, b = spec.split(":", 1)
        pairs.append((a, b))
    if pairs:
        pw_df = pd.concat([
            run_pairwise_comparisons(per_q_by_model, pairs, metric="NDCG@10", n_boot=args.n_boot, seed=args.seed),
            run_pairwise_comparisons(per_q_by_model, pairs, metric="HR@10", n_boot=args.n_boot, seed=args.seed),
        ], ignore_index=True)
        pw_df.to_csv(out_dir / f"pairwise_stats_{tag}.csv", index=False)

    print(f"\n=== P4 Unified Evaluation ({tag}, n={int(subset_mask.sum())}) ===")
    print(summary_df.to_string(index=False))
    if pairs:
        print(f"\n=== Pairwise Bootstrap (n_boot={args.n_boot}, seed={args.seed}, Holm-corrected) ===")
        print(pw_df.to_string(index=False))


if __name__ == "__main__":
    main()

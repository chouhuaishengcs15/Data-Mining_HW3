"""P4 Ranking Format, Canonical Tie-Breaking, and Integrity Checker.

Responsibilities (strictly NO ground-truth answers are read in this module):
1. Canonical ranking rule (`rank_candidates`):
   - Quantize scores with `np.round(scores, decimals=9)` to eliminate BLAS
     floating-point drift (MKL vs OpenBLAS).
   - Sort descending by quantized score, tie-break ascending by `WineID`.
2. Deterministic JSONL(.gz) I/O (`write_rankings_jsonl_gz`, `load_rankings_jsonl_gz`):
   - Schema per line:
     {"question_id": ..., "user_id": ..., "model": ..., "n_candidates": ...,
      "ranked_wine_ids": [...]}
   - Written with gzip `mtime=0` for bit-for-bit reproducibility.
3. Ranking integrity checker (`check_ranking_records`, `check_ranking_file`):
   - Exact question count and order matching P1 `load_questions(split)`.
   - No duplicate `WineID`s; every `ranked_wine_ids` is an exact permutation of
     the question's P1 candidate set (`catalog - exclude`).

CLI usage:
  python model/p4_check.py --split val --rankings /tmp/p4_eval_check/rankings_val_*.jsonl.gz
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "data"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from load_data import load_catalog, load_questions  # noqa: E402

QUANTIZE_DECIMALS = 9


def rank_candidates(scores, wine_ids, decimals=QUANTIZE_DECIMALS):
    """Canonical tie-breaking: round scores to `decimals`, sort score desc then WineID asc.

    Returns (ranked_wine_ids, ranked_scores) as 1D numpy arrays.
    """
    scores = np.asarray(scores, dtype=np.float64)
    wine_ids = np.asarray(wine_ids, dtype=np.int64)
    if scores.shape != wine_ids.shape or scores.ndim != 1:
        raise ValueError("scores and wine_ids must be 1D arrays of equal length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores contain NaN or Inf")
    q_scores = np.round(scores, decimals=decimals)
    order = np.lexsort((wine_ids, -q_scores))
    return wine_ids[order], scores[order]


def build_ranking_records(model_name, questions, score_matrix, catalog_ids, decimals=QUANTIZE_DECIMALS):
    """Convert a dense [n_questions, n_catalog] score matrix into canonical schema records."""
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    col_map = {int(w): j for j, w in enumerate(catalog_ids.tolist())}
    records = []
    for i, q in enumerate(questions):
        cand_ids = np.asarray(q["candidates"], dtype=np.int64)
        cand_cols = np.array([col_map[int(w)] for w in cand_ids], dtype=np.int64)
        ranked_ids, _ = rank_candidates(score_matrix[i, cand_cols], cand_ids, decimals=decimals)
        records.append({
            "question_id": q["question_id"],
            "user_id": int(q["user_id"]),
            "model": model_name,
            "n_candidates": int(len(ranked_ids)),
            "ranked_wine_ids": ranked_ids.tolist(),
        })
    return records


def write_rankings_jsonl_gz(path, records):
    """Write deterministic gzip-compressed JSONL (mtime=0 for bit-reproducibility)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for rec in records:
                line = json.dumps(rec, separators=(",", ":")) + "\n"
                gz.write(line.encode("utf-8"))


def load_rankings_jsonl_gz(path):
    """Read a rankings JSONL(.gz) file into a list of dicts."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_question_specs(split="val"):
    """Load P1 question order, candidate sets, and catalog metadata (NO answers)."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    catalog = load_catalog()
    cat_ids = catalog["WineID"].to_numpy(dtype=np.int64)
    is_tail_map = dict(zip(cat_ids.tolist(), (catalog["PopGroup"] == "tail").tolist()))
    questions = load_questions(split)
    qids = [q["question_id"] for q in questions]
    user_ids = np.array([int(q["user_id"]) for q in questions], dtype=np.int64)
    hlen = np.array([len(q["history"]) for q in questions], dtype=np.int64)
    cand_sets = [set(int(w) for w in q["candidates"]) for q in questions]
    half = np.array(
        ["A" if int(qid.split("_")[-1]) % 2 == 1 else "B" for qid in qids]
        if split == "val"
        else ["T"] * len(qids)
    )
    return {
        "split": split,
        "n": len(qids),
        "n_catalog": len(cat_ids),
        "cat_ids": cat_ids,
        "is_tail_map": is_tail_map,
        "qids": qids,
        "user_ids": user_ids,
        "hlen": hlen,
        "cand_sets": cand_sets,
        "half": half,
    }


def check_ranking_records(records, specs, model_name=None):
    """Verify ranking integrity against P1 question specs (without reading answers).

    Checks:
    - Exact question count and order matching P1.
    - Every `ranked_wine_ids` has no duplicates and equals the question's candidate set.
    - If `n_candidates` is present, it matches `len(ranked_wine_ids)`.

    Returns (inferred_model_name, n_questions).
    """
    if len(records) != specs["n"]:
        raise ValueError(f"Expected {specs['n']} questions, got {len(records)}")

    inferred_name = model_name or records[0].get("model", "unknown")
    for i, rec in enumerate(records):
        qid = rec["question_id"]
        if qid != specs["qids"][i]:
            raise ValueError(
                f"Question order mismatch at index {i}: expected {specs['qids'][i]}, got {qid}"
            )
        ranked = rec["ranked_wine_ids"]
        if "n_candidates" in rec and int(rec["n_candidates"]) != len(ranked):
            raise ValueError(
                f"{qid}: n_candidates={rec['n_candidates']} != len(ranked_wine_ids)={len(ranked)}"
            )
        expected_set = specs["cand_sets"][i]
        if len(ranked) != len(expected_set) or len(ranked) != len(set(ranked)):
            raise ValueError(
                f"{qid}: duplicate or missing candidates (len={len(ranked)}, expected={len(expected_set)})"
            )
        if set(ranked) != expected_set:
            raise ValueError(f"{qid}: ranked_wine_ids does not match P1 candidate set")

    return inferred_name, len(records)


def check_ranking_file(path, split="val", specs=None):
    """Load and verify a single ranking JSONL(.gz) file."""
    if specs is None:
        specs = load_question_specs(split)
    records = load_rankings_jsonl_gz(path)
    model_name, n_q = check_ranking_records(records, specs)
    return {"file": str(path), "model": model_name, "split": split, "questions": n_q, "status": "OK"}


def main():
    ap = argparse.ArgumentParser(description="Verify ranking JSONL(.gz) files against P1 candidate specs.")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--rankings", nargs="+", required=True)
    args = ap.parse_args()

    specs = load_question_specs(args.split)
    results = [check_ranking_file(p, split=args.split, specs=specs) for p in args.rankings]
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

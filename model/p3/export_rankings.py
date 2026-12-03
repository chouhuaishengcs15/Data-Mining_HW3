"""Write full candidate rankings for the final candidate models (one JSON line per question, gzip).

    python model/p3/export_rankings.py --model ItemCF --split val --out <dir>
    python model/p3/export_rankings.py --model all    --split val --out <dir>

Line schema (keys in this order):
    {"question_id": str, "user_id": int, "model": str, "n_candidates": int, "ranked_wine_ids": [int, ...]}
ranked_wine_ids holds EVERY candidate of the question exactly once, best first.
Files are byte-deterministic (gzip mtime = 0): rankings_<split>_<model>.jsonl.gz

--split test reads the test QUESTIONS only (never the answers, which stay blocked by guard.py) and
needs --approved-by-peter. Do not pass that flag before Peter has approved the formal test run and
the final configuration is locked.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import p3data
import recommend
from p3data import load_questions, sha256_bytes


def export(model, split, out_dir, questions=None):
    rec = recommend.build(model)
    qs = load_questions(split) if questions is None else questions
    path = Path(out_dir) / f"rankings_{split}_{model}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        for q in qs:
            cand = recommend.candidate_ids(q)
            ranked, _ = rec.recommend(q["history"], cand)
            line = {"question_id": q["question_id"], "user_id": int(q["user_id"]), "model": model,
                    "n_candidates": int(len(cand)), "ranked_wine_ids": [int(w) for w in ranked]}
            gz.write((json.dumps(line, separators=(",", ":")) + "\n").encode())
    return {"model": model, "split": split, "file": path.name, "questions": len(qs), "seconds": time.perf_counter() - t,
            "sha256": sha256_bytes(path), "bytes": path.stat().st_size, "setting": rec.setting}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a name from recommend.CANDIDATES, or 'all'")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--approved-by-peter", action="store_true", help="required for --split test")
    args = ap.parse_args()
    if args.split == "test" and not args.approved_by_peter:
        raise PermissionError("The test split is locked. Exporting test rankings needs Peter's approval (--approved-by-peter).")
    p3data.guard.install()
    names = list(recommend.CANDIDATES) if args.model == "all" else [args.model]
    for n in names:
        print(json.dumps(export(n, args.split, args.out)))


if __name__ == "__main__":
    main()

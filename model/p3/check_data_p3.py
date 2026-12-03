"""P3 data acceptance: history / validation only.

P1's data/check_data.py also reads the raw ratings (2020-2021 included) and the
test answers, so P3 does not run it. This script checks only what P3 is
allowed to see: history, catalog, wine attributes, validation questions and
answers, and P2's feature matrices. guard.py blocks everything else.

Usage (repo root):  python model/p3/check_data_p3.py      (exit code 1 on failure)
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import p3data
from p3data import DATASET, RESULTS, ROOT, load_bundle, load_catalog, load_history, load_questions, load_wines, sha256_lf

from load_data import load_answers  # noqa: E402  (validation only, below)
from wine_kg import load_item_features  # noqa: E402

ALLOWED = ["catalog.csv", "history.csv", "stats.json", "val_answers.jsonl", "val_questions.jsonl", "wines.csv"]
RESULT = {"checks": [], "notes": []}


def check(name, ok, detail=""):
    ok = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{' - ' + str(detail) if detail != '' else ''}")
    RESULT["checks"].append({"check": name, "pass": ok, "detail": str(detail)})


def git_blob_sha(rel):
    import hashlib
    out = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout
    return hashlib.sha256(out).hexdigest()


def main():
    print("-- files (allowed files only; test answers and data/source are never opened)")
    sums = {}
    for line in (DATASET / "SHA256SUMS").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            h, name = line.split()
            sums[name.strip()] = h
    crlf = []
    for name in ALLOWED:
        p = DATASET / name
        check(f"{name}: content (line endings folded to LF) matches SHA256SUMS", sha256_lf(p) == sums[name])
        check(f"{name}: committed git blob matches SHA256SUMS", git_blob_sha(f"data/dataset/{name}") == sums[name])
        if b"\r\n" in p.read_bytes():
            crlf.append(name)
    RESULT["notes"].append(f"working-tree files with CRLF line endings (content otherwise identical): {crlf}")
    print("   note: CRLF working-tree files:", crlf or "none")

    hist, cat, wines = load_history(), load_catalog(), load_wines()
    stats = json.loads((DATASET / "stats.json").read_text(encoding="utf-8"))

    print("-- history")
    check("history rows", len(hist) == stats["history"]["ratings"] == 105143, len(hist))
    check("history ends before 2020-01-01", hist["Date"].max() < pd.Timestamp("2020-01-01"), hist["Date"].max())
    check("Liked flag == (Rating >= 4.0)", ((hist["Rating"] >= 4.0).astype(int) == hist["Liked"]).all())
    check("one row per (user, wine)", not hist.duplicated(["UserID", "WineID"]).any())
    check("history likes / users / wines match stats.json",
          (int(hist["Liked"].sum()), hist["UserID"].nunique(), hist["WineID"].nunique())
          == (stats["history"]["likes"], stats["history"]["users"], stats["history"]["wines"]),
          (int(hist["Liked"].sum()), hist["UserID"].nunique(), hist["WineID"].nunique()))

    print("-- wines and catalog")
    check("1,007 wines, unique ids, no missing attribute",
          len(wines) == 1007 and wines["WineID"].is_unique and not wines.isna().any().any())
    check("catalog has 911 wines sorted by WineID", len(cat) == 911 and (np.diff(cat["WineID"]) > 0).all())
    check("catalog is a subset of wines", set(cat["WineID"]) <= set(wines["WineID"]))
    likes = hist[hist["Liked"] == 1].groupby("WineID").size()
    check("catalog HistoryLikes == likes counted from history.csv",
          (cat["HistoryLikes"].to_numpy() == likes.reindex(cat["WineID"]).fillna(0).to_numpy()).all())
    check("PopGroup head/tail counts match stats.json",
          ((cat["PopGroup"] == "head").sum(), (cat["PopGroup"] == "tail").sum())
          == (stats["catalog"]["head_wines"], stats["catalog"]["tail_wines"]))
    check("every head wine has at least as many likes as every tail wine",
          cat.loc[cat["PopGroup"] == "head", "HistoryLikes"].min() >= cat.loc[cat["PopGroup"] == "tail", "HistoryLikes"].max())

    print("-- validation questions")
    qs = load_questions("val")
    ans = load_answers("val")
    check("4,535 questions with unique ids and unique users",
          len(qs) == 4535 == len({q["question_id"] for q in qs}) == len({q["user_id"] for q in qs}))
    liked = hist[hist["Liked"] == 1].sort_values("Date", kind="stable")
    liked_by_user = liked.groupby("UserID")["WineID"].agg(list).to_dict()
    rated_by_user = hist.groupby("UserID")["WineID"].agg(set).to_dict()
    check("q['history'] == the user's liked wines in history.csv (same set)",
          all(set(q["history"]) == set(liked_by_user[q["user_id"]]) and len(q["history"]) == len(liked_by_user[q["user_id"]]) for q in qs))
    same_order = sum(q["history"] == liked_by_user[q["user_id"]] for q in qs)
    check("q['history'] is ordered oldest first", same_order == len(qs), f"{same_order}/{len(qs)} identical order")
    check("every question has >= 3 history likes", min(len(q["history"]) for q in qs) >= 3)
    check("exclude == every wine the user rated before 2020",
          all(set(q["exclude"]) == rated_by_user[q["user_id"]] for q in qs))
    catalog_ids = cat["WineID"].tolist()
    check("q['candidates'] == catalog - exclude, in catalog order",
          all(q["candidates"] == [w for w in catalog_ids if w not in set(q["exclude"])] for q in qs))
    check("no history wine is a candidate", all(not (set(q["history"]) & set(q["candidates"])) for q in qs))
    n_cand = sorted(len(q["candidates"]) for q in qs)
    check("candidate counts (min, median, max) match stats.json",
          [n_cand[0], int(np.median(n_cand)), n_cand[-1]] == stats["val"]["candidates_min_median_max"],
          [n_cand[0], int(np.median(n_cand)), n_cand[-1]])
    check("one answer per question", set(ans) == {q["question_id"] for q in qs})
    check("ground truth is among its question's candidates", all(ans[q["question_id"]] in set(q["candidates"]) for q in qs))
    tail = set(cat.loc[cat["PopGroup"] == "tail", "WineID"])
    check("tail-answer count matches stats.json", sum(ans[q["question_id"]] in tail for q in qs) == stats["val"]["tail_answers"])
    b = load_bundle("val")
    buckets = {k.replace("history ", ""): int(((b.hlen >= lo) & (b.hlen <= hi)).sum()) for k, (lo, hi) in p3data.HIST_BUCKETS.items()}
    check("history-length buckets match stats.json", buckets == stats["val"]["questions_by_history_likes"], buckets)
    check("validation halves: A (odd ids) 2,268 / B (even ids) 2,267",
          ((b.half == "A").sum(), (b.half == "B").sum()) == (2268, 2267))
    check("bundle candidate mask equals q['candidates']",
          all(b.candidates(i).tolist() == q["candidates"] for i, q in enumerate(qs)))

    print("-- P2 feature matrices")
    for variant, d in (("raw", 1476), ("processed", 1403)):
        X, ids, vocab = load_item_features(variant)
        check(f"[{variant}] shape 1007 x {d}", X.shape == (1007, d) and len(vocab) == d, X.shape)
        check(f"[{variant}] rows aligned with sorted WineID of wines.csv", np.array_equal(ids, b.all_ids))
        check(f"[{variant}] rows L2-normalized, finite, non-negative",
              np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5) and np.isfinite(X).all() and (X >= 0).all())
        known = set(ids.tolist())
        check(f"[{variant}] every history and candidate wine has a feature row",
              set(hist["WineID"]) <= known and set(cat["WineID"]) <= known)

    fails = [c["check"] for c in RESULT["checks"] if not c["pass"]]
    RESULT["summary"] = {"total": len(RESULT["checks"]), "failed": len(fails)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_acceptance.json").write_text(json.dumps(RESULT, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8", newline="\n")
    print(f"\n{len(fails)} failed" if fails else f"\nall {len(RESULT['checks'])} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

"""How much do the candidate models' validation ranks depend on the numerical library?

The committed results were produced with Anaconda's numpy build. Under another build (for example the pip
wheels, which use OpenBLAS) floating-point rounding differs in the last bits. For most models that changes
nothing, but the pure content models have many candidates whose scores are mathematically equal, and the
order among such near-ties then follows the rounding instead of the WineID rule.

This script recomputes the answer rank of every validation question for every candidate model in the
CURRENT environment and compares it with the committed per-question results.

    python model/check_environment_sensitivity.py            # prints the table
    python model/check_environment_sensitivity.py --write    # also writes results/P3_Final/environment_sensitivity.csv

Validation only; answers are used to locate the rank, exactly as evaluate.py does.
"""
import argparse
import json
import platform
import sys

import numpy as np
import pandas as pd

import evaluate
import p3data
import recommend
from p3data import ROOT, load_questions


def blas_name():
    try:
        cfg = np.show_config(mode="dicts")
        b = cfg["Build Dependencies"]["blas"]
        return f"{b.get('name')} {b.get('version')}"
    except Exception:                       # older numpy
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    qs, b = load_questions("val"), p3data.load_bundle("val")
    ans = evaluate.load_val_answer_cols(b)
    saved = {}
    for folder in ("P3", "P3_L2", "P3_L2D"):
        d = pd.read_csv(ROOT / "results" / folder / "per_question_metrics.csv.gz")
        for m, g in d.groupby("model"):
            saved.setdefault(m, g.set_index("question_id")["ground_truth_rank"])
    B, rows = b.half == "B", []
    for name, (_, _, gate, _) in recommend.CANDIDATES.items():
        rec = recommend.build(name)
        rk = np.array([list(rec.recommend(q["history"], recommend.candidate_ids(q))[0]).index(int(b.items[ans[i]])) + 1
                       for i, q in enumerate(qs)])
        old = saved[gate].loc[b.qids].to_numpy()
        mo, mn = evaluate.summarize(old[B]), evaluate.summarize(rk[B])
        rows.append({"model": name, "questions": int(b.n), "questions_with_a_different_answer_rank": int((rk != old).sum()),
                     "max_abs_rank_change": int(np.abs(rk - old).max()),
                     "questions_whose_top10_membership_changed": int(((rk <= 10) != (old <= 10)).sum()),
                     **{f"{k}_B_committed": mo[k] for k in mo}, **{f"{k}_B_this_environment": mn[k] for k in mn}})
    df = pd.DataFrame(rows)
    env = {"python": sys.version.split()[0], "numpy": np.__version__, "blas": blas_name(), "platform": platform.platform()}
    pd.set_option("display.width", 250)
    print(json.dumps(env))
    print(df.to_string(index=False, float_format="%.6f"))
    if args.write:
        out = ROOT / "results" / "P3_Final"
        (out / "environment_sensitivity.csv").write_text(df.to_csv(index=False, lineterminator="\n", float_format="%.6f"),
                                                         encoding="utf-8", newline="\n")
        (out / "environment_sensitivity.json").write_text(json.dumps({
            "committed_results_environment": "Anaconda Python 3.13.5, numpy 2.1.3 (Anaconda build)",
            "compared_environment": env,
            "reading": "0 in questions_with_a_different_answer_rank means the model is reproduced exactly in the compared environment.",
            "cause": "near-ties among candidates with mathematically equal scores (raw one-hot content features); "
                     "their order follows floating-point rounding, which differs between BLAS builds"}, indent=2) + "\n",
            encoding="utf-8", newline="\n")
        print("wrote results/P3_Final/environment_sensitivity.{csv,json}")


if __name__ == "__main__":
    main()

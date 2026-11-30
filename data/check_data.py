"""Independent checks of data/dataset/ (integrity, split, leakage).

The expected values are recomputed here from the source CSVs with separate
code. prepare_data.py is imported only for the rebuild tests at the end.
Any failure exits with status 1.

Usage: .venv/bin/python data/check_data.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import load_data  # noqa: E402
import prepare_data as prep  # noqa: E402

DS, SRC = HERE / "dataset", HERE / "source"
V0, T0, T1 = (pd.Timestamp(x) for x in ("2020-01-01", "2021-01-01", "2022-01-01"))
failed = []


def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}{' - ' + str(detail) if detail else ''}")
    if not ok:
        failed.append(label)


def main():
    raw = pd.read_csv(SRC / "XWines_Slim_150K_ratings.csv", parse_dates=["Date"],
                      dtype={"Vintage": "string"})
    raw["key"] = list(zip(raw.UserID, raw.WineID))
    hist = load_data.load_history()
    cat = load_data.load_catalog()
    wines = load_data.load_wines()

    print("\n-- files")
    bad = [line.split()[1] for line in (DS / "SHA256SUMS").read_text().splitlines()
           if hashlib.sha256((DS / line.split()[1]).read_bytes()).hexdigest() != line.split()[0]]
    check("dataset files match SHA256SUMS", not bad, bad or "")
    check("no file over GitHub's 100 MB limit",
          all(p.stat().st_size < 100e6 for d in (DS, SRC) for p in d.iterdir()))

    print("\n-- cleaning")
    check("each user-wine pair appears once in the source", raw.key.is_unique)
    check("ratings are 1-5 in half steps", set(raw.Rating) <= {x / 2 for x in range(2, 11)})
    leaky = {"Body", "Acidity", "Vintages", "Website"} & set(wines.columns)
    check("review-derived / future wine columns removed", not leaky, leaky or "")
    check("wine attributes complete, Grapes/Harmonize are non-empty lists",
          not wines.isna().any().any()
          and all(isinstance(v, list) and v for c in ("Grapes", "Harmonize") for v in wines[c]))

    print("\n-- history and catalog")
    want = raw[raw.Date < V0]
    check("history = every source rating before 2020, nothing else",
          len(hist) == len(want) and set(zip(hist.UserID, hist.WineID)) == set(want.key)
          and hist.Date.max() < V0, f"{len(hist):,} rows, last {hist.Date.max()}")
    check("Liked flag equals Rating >= 4", ((hist.Rating >= 4).astype(int) == hist.Liked).all())
    likes = want[want.Rating >= 4].groupby("WineID").size()
    check("catalog = wines liked in history, popularity from history only",
          dict(zip(cat.WineID, cat.HistoryLikes)) == likes.to_dict(), f"{len(cat)} wines")
    check("every catalog wine has attributes", set(cat.WineID) <= set(wines.WineID))

    catalog = set(cat.WineID)
    liked_hist = want[want.Rating >= 4].sort_values(["Date", "RatingID"])
    profile = liked_hist.groupby("UserID").WineID.apply(list).to_dict()
    for split, lo, hi in (("val", V0, T0), ("test", T0, T1)):
        print(f"\n-- {split}")
        qs, ans = load_data.load_questions(split), load_data.load_answers(split)
        win = raw[(raw.Date >= lo) & (raw.Date < hi) & (raw.Rating >= 4)
                  & raw.WineID.isin(catalog)].sort_values(["Date", "RatingID"])
        first = win.drop_duplicates("UserID").set_index("UserID").WineID.to_dict()
        rated = raw[raw.Date < lo].groupby("UserID").WineID.apply(set).to_dict()
        expect = {u for u in first if len(profile.get(u, [])) >= 3}
        check("exactly the eligible users, one question each",
              {q["user_id"] for q in qs} == expect and len(qs) == len(expect), f"{len(qs):,}")
        check("question ids and answer ids match one to one",
              len(ans) == len(qs) and {q["question_id"] for q in qs} == set(ans))
        check("question fields contain no answer",
              all(set(q) == {"question_id", "user_id", "history", "exclude", "candidates"}
                  for q in qs))
        check("history = the user's pre-2020 likes, in time order",
              all(q["history"] == profile[q["user_id"]] for q in qs))
        check("exclude = wines rated before the window only",
              all(set(q["exclude"]) == rated[q["user_id"]] for q in qs))
        check("candidates = catalog - exclude, same order every time",
              all(set(q["candidates"]) == catalog - set(q["exclude"])
                  and q["candidates"] == sorted(q["candidates"]) for q in qs))
        check("answer = first liked catalog wine inside the window",
              all(ans[q["question_id"]] == first[q["user_id"]] for q in qs))
        check("answer is always in candidates and never in history",
              all(ans[q["question_id"]] in set(q["candidates"])
                  and ans[q["question_id"]] not in q["history"] for q in qs))

    print("\n-- rebuild tests")
    full, _ = prep.load_ratings()

    def build(r):
        h = r[r.Date < V0]
        c = prep.build_catalog(h)
        return h, c, prep.build_questions(r, h, c, "val")

    def same(a, b):
        return a[0].equals(b[0]) and a[1].equals(b[1]) and a[2] == b[2]

    base = build(full)
    stored = [json.loads(x) for x in (DS / "val_questions.jsonl").read_text().splitlines()]
    check("rebuilding gives the stored validation questions", base[2][0] == stored)
    check("deleting all 2021 data changes nothing in history, catalog or validation",
          same(base, build(full[full.Date < T0])))
    pre = full[full.Date < V0]
    check("deleting all 2020-2021 data changes nothing in history or catalog",
          pre.equals(base[0]) and prep.build_catalog(pre).equals(base[1]))
    # Replace every 2021 rating with one liked catalog wine. Using a catalog wine
    # keeps every original test user eligible, so all of them can be compared.
    # (Which users get a question depends on 2021 by definition; inputs must not.)
    fake = full.copy()
    m = fake.Date >= T0
    fake.loc[m, "WineID"] = int(cat.WineID.iloc[0])
    fake.loc[m, "Liked"] = 1
    a = {q["user_id"]: q for q in prep.build_questions(full, base[0], base[1], "test")[0]}
    b = {q["user_id"]: q for q in prep.build_questions(fake, base[0], base[1], "test")[0]}
    shared = a.keys() & b.keys()
    check("replacing all 2021 ratings does not change any test input",
          len(shared) == len(a) and all(
              a[u]["history"] == b[u]["history"] and a[u]["exclude"] == b[u]["exclude"]
              for u in shared), f"{len(shared):,} of {len(a):,} test users compared")

    print(f"\n{'ALL CHECKS PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()

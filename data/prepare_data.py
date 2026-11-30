"""Build the shared HW3 dataset from X-Wines Slim: cleaning, split, questions.

Everyone must use the files this script writes to data/dataset/. The output has
no randomness: the same source files always give byte-identical results.

Task: given the wines a user liked before, rank wines they have not rated so
that the next new wine they like is near the top (one answer per question).

Usage: .venv/bin/python data/prepare_data.py   (then run check_data.py)
"""
import ast
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "source", HERE / "dataset"

LIKE = 4.0                             # rating >= LIKE is a positive ("liked")
MIN_LIKES = 3                          # liked wines in history needed for a question
VAL_START = pd.Timestamp("2020-01-01")   # history is everything before this
TEST_START = pd.Timestamp("2021-01-01")
TEST_END = pd.Timestamp("2022-01-01")
HEAD_SHARE = 0.20                      # head = top 20% of the catalog by history likes
WINDOWS = {"val": (VAL_START, TEST_START), "test": (TEST_START, TEST_END)}

# Body, Acidity: the authors built them largely from user reviews collected in
#   Feb-Mar 2022, so they may contain test-period reviews (TA rule: not allowed).
# Vintages: scraped in 2022, can list vintages that did not exist yet.
# Website: not a wine property, 10.6% missing.  Code: duplicates Country.
DROP_WINE_COLUMNS = ["Body", "Acidity", "Vintages", "Website", "Code"]
LIST_COLUMNS = ["Grapes", "Harmonize"]


def load_ratings():
    d = pd.read_csv(SRC / "XWines_Slim_150K_ratings.csv", dtype={"Vintage": "string"})
    n_raw = len(d)
    d["Date"] = pd.to_datetime(d["Date"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    valid = d["Rating"].between(1, 5) & (d["Rating"] * 2 % 1 == 0)
    if not valid.all() or d.isna().any().any():
        raise ValueError("unexpected missing or out-of-scale ratings")
    # Rule: one rating per user-wine pair (the first). Slim already satisfies it.
    d = (d.sort_values(["Date", "RatingID"])
          .drop_duplicates(["UserID", "WineID"]).reset_index(drop=True))
    d["Liked"] = (d["Rating"] >= LIKE).astype(int)
    return d, n_raw


def load_wines():
    w = pd.read_csv(SRC / "XWines_Slim_1K_wines.csv").drop(columns=DROP_WINE_COLUMNS)
    for c in LIST_COLUMNS:  # "['Beef', 'Lamb']" -> valid JSON: ["Beef", "Lamb"]
        w[c] = w[c].map(lambda s: json.dumps(ast.literal_eval(s), ensure_ascii=False))
    if w["WineID"].duplicated().any() or w.isna().any().any():
        raise ValueError("unexpected duplicate wine or missing attribute")
    return w.sort_values("WineID").reset_index(drop=True)


def build_catalog(history):
    """Wines with at least one like in history. Uses nothing from val/test."""
    likes = history[history["Liked"] == 1].groupby("WineID").size()
    cat = likes.rename("HistoryLikes").reset_index().sort_values("WineID")
    n_head = round(len(cat) * HEAD_SHARE)
    cut = cat["HistoryLikes"].nlargest(n_head).min()
    cat["PopGroup"] = (cat["HistoryLikes"] >= cut).map({True: "head", False: "tail"})
    return cat.reset_index(drop=True)


def build_questions(ratings, history, catalog, name):
    """Recommendation time = first moment of the window.

    history : wines liked before 2020 (the same model input for val and test)
    exclude : wines rated before the window starts, with any score
    answer  : the first liked wine inside the window that is in the catalog
    candidates (not stored) = catalog - exclude; see load_data.py
    """
    start, end = WINDOWS[name]
    liked = history[history["Liked"] == 1]
    profile = liked.groupby("UserID")["WineID"].apply(list)
    profile = profile[profile.map(len) >= MIN_LIKES]
    window = ratings[(ratings["Date"] >= start) & (ratings["Date"] < end)
                     & (ratings["Liked"] == 1) & ratings["UserID"].isin(profile.index)]
    in_catalog = window["WineID"].isin(set(catalog["WineID"]))
    answers = (window[in_catalog].drop_duplicates("UserID").sort_values("UserID"))
    before = ratings[ratings["Date"] < start]
    rated = before.groupby("UserID")["WineID"].apply(lambda s: sorted(s.tolist()))

    questions, keys = [], []
    for i, r in enumerate(answers.itertuples(index=False), start=1):
        qid = f"{name}_{i:05d}"
        questions.append({"question_id": qid, "user_id": int(r.UserID),
                          "history": [int(x) for x in profile[r.UserID]],
                          "exclude": [int(x) for x in rated[r.UserID]]})
        keys.append({"question_id": qid, "answer": int(r.WineID)})
    info = {"users_with_enough_history": int(len(profile)),
            "users_with_a_liked_wine_in_window": int(window["UserID"].nunique()),
            "questions": len(questions),
            "liked_ratings_in_window": int(len(window)),
            "liked_ratings_outside_catalog": int((~in_catalog).sum())}
    return questions, keys, info


def gini(counts):
    x = sorted(counts)
    n, total = len(x), sum(x)
    return (2 * sum((i + 1) * v for i, v in enumerate(x)) / (n * total)) - (n + 1) / n


def summarize(d):
    users, wines = d["UserID"].nunique(), d["WineID"].nunique()
    return {"ratings": int(len(d)), "likes": int(d["Liked"].sum()),
            "like_rate": round(float(d["Liked"].mean()), 4),
            "users": int(users), "wines": int(wines),
            "sparsity": round(1 - len(d) / (users * wines), 4),
            "first": str(d["Date"].min()), "last": str(d["Date"].max())}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))


def main():
    OUT.mkdir(exist_ok=True)
    ratings, n_raw = load_ratings()
    wines = load_wines()
    if not set(ratings["WineID"]) <= set(wines["WineID"]):
        raise ValueError("rated wine missing from the wine file")

    history = ratings[ratings["Date"] < VAL_START]
    catalog = build_catalog(history)
    cols = ["UserID", "WineID", "Rating", "Liked", "Date"]
    history[cols].to_csv(OUT / "history.csv", index=False)
    wines.to_csv(OUT / "wines.csv", index=False)
    catalog.to_csv(OUT / "catalog.csv", index=False)

    likes = catalog["HistoryLikes"]
    top5 = round(len(catalog) * 0.05)
    per_user = history[history["Liked"] == 1].groupby("UserID").size()
    stats = {
        "settings": {"like_threshold": LIKE, "min_history_likes": MIN_LIKES,
                     "val_start": str(VAL_START.date()), "test_start": str(TEST_START.date()),
                     "test_end_exclusive": str(TEST_END.date()), "head_share": HEAD_SHARE,
                     "dropped_wine_columns": DROP_WINE_COLUMNS},
        "raw_rating_rows": n_raw,
        "removed_duplicate_user_wine_rows": n_raw - len(ratings),
        "all": summarize(ratings),
        "history": summarize(history),
        "history_likes_per_user_quantiles":
            {str(q): int(per_user.quantile(q)) for q in (.1, .25, .5, .75, .9)},
        "catalog": {
            "wines": int(len(catalog)),
            "head_wines": int((catalog["PopGroup"] == "head").sum()),
            "tail_wines": int((catalog["PopGroup"] == "tail").sum()),
            "head_min_history_likes": int(likes[catalog["PopGroup"] == "head"].min()),
            "top5pct_wines": top5,
            "top5pct_share_of_history_likes": round(float(likes.nlargest(top5).sum() / likes.sum()), 4),
            "share_of_wines_with_under_10_likes": round(float((likes < 10).mean()), 4),
            "gini_history_likes": round(gini(likes.tolist()), 4)},
    }
    group = dict(zip(catalog["WineID"], catalog["PopGroup"]))
    for name in WINDOWS:
        questions, keys, info = build_questions(ratings, history, catalog, name)
        write_jsonl(OUT / f"{name}_questions.jsonl", questions)
        write_jsonl(OUT / f"{name}_answers.jsonl", keys)
        sizes = pd.Series([len(catalog) - len(set(q["exclude"]) & set(group)) for q in questions])
        n_hist = pd.Series([len(q["history"]) for q in questions])
        info["candidates_min_median_max"] = [int(sizes.min()), int(sizes.median()), int(sizes.max())]
        info["tail_answers"] = sum(group[k["answer"]] == "tail" for k in keys)
        info["questions_by_history_likes"] = {
            "3-4": int(n_hist.between(3, 4).sum()),
            "5-6": int(n_hist.between(5, 6).sum()), "7-9": int(n_hist.between(7, 9).sum()),
            "10+": int((n_hist >= 10).sum())}
        stats[name] = info
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    files = sorted(p for p in OUT.iterdir() if p.name != "SHA256SUMS" and p.is_file())
    (OUT / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

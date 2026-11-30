"""Feasibility analysis: wine recommendation on X-Wines (Slim and a Full sample).

Task being checked: given the wines a user liked before, predict the next NEW
wine they like (rating >= 4.0). Only a user's first rating of a wine is kept.

Test data is only COUNTED here. Every method comparison uses validation only.

Not used on purpose: the wines file's `Vintages` column (collected in 2022, so
it can describe the future), `Body` and `Acidity` (built largely from user
reviews collected in 2022, so they may contain test-period reviews), and any statistic computed from val/test ratings.

Source: de Azambuja, Morais & Filipe (2023), doi:10.3390/bdcc7010020
Usage: .venv/bin/python data/analyze_xwines.py
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
RAW, OUT = HERE / "raw" / "xwines", HERE / "processed"
OUT.mkdir(exist_ok=True)
(OUT / ".gitignore").write_text("*\n!.gitignore\n")

POS, SEED, N_BOOT, FULL_USERS = 4.0, 42, 1000, 10_000
# (name, validation start, test start, test end [exclusive])
SPLITS = [("12-month", "2020-01-01", "2021-01-01", "2022-01-01"),
          ("6-month", "2021-01-01", "2021-07-01", "2022-01-01")]
MAIN = SPLITS[0]
MIN_HIST = 3
BASIC = ["Type", "Country"]
RICH = BASIC + ["Elaborate", "Grapes", "Harmonize", "RegionName", "WineryName"]
METHODS = ["random", "MostPop", "ItemCF", "Content-basic", "Content-rich"]
DESIGNS = ["99 random", "99 by popularity", "all unseen"]


def pct(x):
    return f"{100 * x:.1f}%"


def load_ratings(path):
    d = pd.read_csv(path, usecols=["RatingID", "UserID", "WineID", "Rating", "Date"],
                    dtype={"RatingID": "int64", "UserID": "int64",
                           "WineID": "int64", "Rating": "float32"})
    d["Date"] = pd.to_datetime(d["Date"])
    return (d.sort_values(["Date", "RatingID"])
             .drop_duplicates(["UserID", "WineID"]).reset_index(drop=True))


def item_features(wines, items, columns):
    """TF-IDF weighted, L2-normalised multi-hot attributes, one row per wine."""
    w = wines.set_index("WineID").loc[items]
    rows, cols, vocab = [], [], {}
    for c in columns:
        for i, v in enumerate(w[c]):
            vals = ast.literal_eval(v) if c in ("Grapes", "Harmonize") else [v]
            for x in set(vals):
                rows.append(i)
                cols.append(vocab.setdefault((c, x), len(vocab)))
    F = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(items), len(vocab)))
    idf = np.log(len(items) / np.asarray((F > 0).sum(0)).ravel()) + 1
    F = F @ sp.diags(idf)
    norm = np.sqrt(np.asarray(F.multiply(F).sum(1)).ravel())
    return (sp.diags(1 / np.maximum(norm, 1e-12)) @ F).tocsr()


def describe(name, d):
    pos = d[d.Rating >= POS]
    nu, ni, n = d.UserID.nunique(), d.WineID.nunique(), len(d)
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    print(f"ratings {n:,} (first per user-wine) | users {nu:,} | wines {ni:,} "
          f"| sparsity {100 * (1 - n / (nu * ni)):.2f}%")
    print(f"dates {d.Date.min()} .. {d.Date.max()}")
    print(f"positives (>= {POS}): {len(pos):,} ({pct(len(pos) / n)})")
    pu = pos.groupby("UserID").size()
    pi = pos.groupby("WineID").size().reindex(d.WineID.unique(), fill_value=0)
    print("positives per user, quantiles:",
          pu.quantile([.1, .25, .5, .75, .9, .99]).astype(int).to_dict())
    top = max(1, round(ni * .05))
    print(f"top 5% wines ({top}) hold {pct(pi.nlargest(top).sum() / len(pos))} of positives; "
          f"wines with <10 positives: {pct((pi < 10).mean())}")
    ties = d.duplicated(["UserID", "Date"], keep=False).mean()
    print(f"ratings sharing the exact same user+second: {pct(ties)}")


def feasibility(d):
    pos = d[d.Rating >= POS]
    rows = []
    for split, v0, t0, t1 in SPLITS:
        v0, t0, t1 = map(pd.Timestamp, (v0, t0, t1))
        hist = pos[pos.Date < v0]
        n_hist = hist.groupby("UserID").size()
        warm = set(hist.WineID)
        for win, lo, hi in (("val", v0, t0), ("test", t0, t1)):
            w = pos[(pos.Date >= lo) & (pos.Date < hi)]
            for k in (3, 5, 10):
                q = w[w.UserID.isin(n_hist.index[n_hist >= k])]
                qw = q[q.WineID.isin(warm)]
                rows.append(dict(split=split, window=win, min_hist=k,
                                 eligible_users=int((n_hist >= k).sum()),
                                 question_users=qw.UserID.nunique(),
                                 positives=len(q),
                                 cold_wine_pct=round(100 * (1 - len(qw) / max(1, len(q))), 1)))
    return pd.DataFrame(rows)


def evaluate(name, d, wines):
    """VALIDATION ONLY. One question per user: their first new liked wine."""
    _, v0, t0, _ = MAIN
    v0, t0 = pd.Timestamp(v0), pd.Timestamp(t0)
    pos = d[d.Rating >= POS]
    hist = pos[pos.Date < v0]
    items = np.array(sorted(hist.WineID.unique()))
    idx = {w: i for i, w in enumerate(items)}
    ucode, users = pd.factorize(hist.UserID)
    icode = hist.WineID.map(idx).to_numpy()
    X = sp.csr_matrix((np.ones(len(hist)), (ucode, icode)), shape=(len(users), len(items)))
    urow = {u: i for i, u in enumerate(users)}
    pop = np.asarray(X.sum(0)).ravel()
    Xn = (X @ sp.diags(1 / np.sqrt(pop))).tocsc()  # cosine item-item CF
    XnT = Xn.T.tocsr()
    feats = {"Content-basic": item_features(wines, items, BASIC),
             "Content-rich": item_features(wines, items, RICH)}
    n_hist = hist.groupby("UserID").size()
    ok = n_hist.index[n_hist >= MIN_HIST]
    q = pos[(pos.Date >= v0) & (pos.Date < t0) & pos.UserID.isin(ok) & pos.WineID.isin(idx)]
    q = q.drop_duplicates("UserID").sort_values("UserID")  # d is sorted by time
    # every wine rated before the question (any score) is excluded, not just liked ones
    before = d[(d.Date < t0) & d.UserID.isin(q.UserID)]
    before = {u: g for u, g in before.groupby("UserID")}

    # tail = wines outside the top 20% by history popularity
    cut = np.sort(pop)[::-1][max(0, round(len(items) * .2) - 1)]
    rng = np.random.default_rng(SEED)
    ranks = {(dn, m): [] for dn in DESIGNS for m in METHODS}
    tail = []
    for r in q.itertuples():
        g = before[r.UserID]
        known = [idx[w] for w in g.WineID[g.Date <= r.Date] if w in idx and w != r.WineID]
        ans, row = idx[r.WineID], X[urow[r.UserID]]
        free = np.ones(len(items), bool)
        free[known] = False
        free[ans] = False
        pool = np.flatnonzero(free)
        liked = row.indices
        score = {"random": np.zeros(len(items)), "MostPop": pop,
                 "ItemCF": XnT @ np.asarray(Xn[:, liked].sum(1)).ravel()}
        for m, F in feats.items():
            score[m] = F @ np.asarray(F[liked].mean(0)).ravel()
        p = pop[pool] / pop[pool].sum()
        cands = {"99 random": rng.choice(pool, 99, replace=False),
                 "99 by popularity": rng.choice(pool, 99, replace=False, p=p),
                 "all unseen": pool}
        tie = rng.random(len(items))
        for dn, neg in cands.items():
            for m, s in score.items():
                better = (s[neg] > s[ans] + 1e-12) | (
                    (np.abs(s[neg] - s[ans]) <= 1e-12) & (tie[neg] > tie[ans]))
                ranks[dn, m].append(int(better.sum()) + 1)
        tail.append(pop[ans] < cut)
    tail = np.array(tail)
    R = {k: np.array(v) for k, v in ranks.items()}
    ndcg = {k: np.where(v <= 10, 1 / np.log2(v + 1), 0) for k, v in R.items()}

    print(f"\nvalidation users {len(q):,} | wines in history {len(items):,} "
          f"| answers in the tail {pct(tail.mean())}")
    rows = [{"candidates": dn, **{m: f"{(R[dn, m] <= 10).mean():.3f}/{ndcg[dn, m].mean():.3f}"
                                  for m in METHODS}} for dn in DESIGNS]
    print("HR@10/NDCG@10")
    print(pd.DataFrame(rows).to_string(index=False))
    rows = [{"candidates": dn, "answers": label, "n": int(mask.sum()),
             **{m: f"{(R[dn, m][mask] <= 10).mean():.3f}" for m in METHODS}}
            for dn in DESIGNS[1:] for label, mask in (("head", ~tail), ("tail", tail))]
    print("HR@10 by answer popularity")
    print(pd.DataFrame(rows).to_string(index=False))
    b = np.random.default_rng(SEED)
    boot = [b.integers(0, len(q), len(q)) for _ in range(N_BOOT)]
    print("NDCG@10 difference, 95% bootstrap CI over users")
    for dn in DESIGNS[1:]:
        for m1, m2 in (("Content-rich", "Content-basic"), ("ItemCF", "MostPop"),
                       ("Content-rich", "MostPop")):
            diff = ndcg[dn, m1] - ndcg[dn, m2]
            lo, hi = np.percentile([diff[i].mean() for i in boot], [2.5, 97.5])
            print(f"  {dn}: {m1} - {m2} = {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return dict(validation_users=len(q), items=len(items),
                results={f"{dn} | {m}": [round(float((R[dn, m] <= 10).mean()), 4),
                                         round(float(ndcg[dn, m].mean()), 4)]
                         for dn in DESIGNS for m in METHODS})


def sample_full(d):
    """Sample users by HISTORY activity only, and keep all of their ratings."""
    h = d[(d.Rating >= POS) & (d.Date < pd.Timestamp(MAIN[1]))]
    n = h.groupby("UserID").size()
    eligible = np.sort(n.index[n >= MIN_HIST].to_numpy())
    pick = np.random.default_rng(SEED).choice(eligible, FULL_USERS, replace=False)
    print(f"\n[full sample] {len(eligible):,} users have >= {MIN_HIST} liked wines "
          f"before {MAIN[1]}; sampled {FULL_USERS:,}")
    return d[d.UserID.isin(pick)].reset_index(drop=True)


def main():
    out = {}
    slim = load_ratings(RAW / "XWines_Slim_150K_ratings.csv")
    full = load_ratings(RAW / "XWines_Full_21M_ratings.zip")
    jobs = [("Slim", slim, RAW / "XWines_Slim_1K_wines.csv"),
            ("Full (all users, counts only)", full, None),
            ("Full sample", None, RAW / "XWines_Full_100K_wines.csv")]
    for name, d, wine_file in jobs:
        if d is None:
            d = sample_full(full)
        describe(name, d)
        table = feasibility(d)
        print("\nUsable questions (test is only counted):")
        print(table.to_string(index=False))
        out[name] = {"questions": table.to_dict("records")}
        if wine_file is not None:
            out[name].update(evaluate(name, d, pd.read_csv(wine_file)))
    (OUT / "summary_xwines.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

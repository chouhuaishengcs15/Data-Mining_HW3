"""P2 exploratory data analysis (history period only).

Reads only data/dataset/{history,wines,catalog}.csv and the val/test QUESTION
files (history lengths only; never the answers). Writes figures and tables to
results/EDA/.

Usage (from the repo root):  python EDA/eda.py
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wine_kg import (ROOT, load_catalog, load_history, normalize_wines,  # noqa: E402
                     value_counts_list)

sys.path.insert(0, str(ROOT / "data"))
from load_data import load_questions  # noqa: E402

OUT = ROOT / "results" / "EDA"
BLUE, ORANGE, AQUA, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#52514e"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e5e1",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def lorenz(values):
    x = np.sort(np.asarray(values, dtype=float))
    return np.insert(np.cumsum(x) / x.sum(), 0, 0)


# ---------------------------------------------------------------------------
def fig_long_tail(catalog, stats):
    likes = catalog["HistoryLikes"].sort_values(ascending=False).to_numpy()
    n_head = int((catalog["PopGroup"] == "head").sum())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    rank = np.arange(1, len(likes) + 1)
    a.bar(rank[:n_head], likes[:n_head], width=1.0, color=BLUE, label=f"head ({n_head} wines)")
    a.bar(rank[n_head:], likes[n_head:], width=1.0, color=ORANGE, label=f"tail ({len(likes) - n_head} wines)")
    a.set_yscale("log")
    a.set_xlabel("Wine rank by history likes")
    a.set_ylabel("Likes before 2020 (log scale)")
    a.set_title("(a) Item popularity: long tail", loc="left", fontsize=9)
    a.legend()
    L = lorenz(likes)
    x = np.linspace(0, 1, len(L))
    b.plot(x * 100, L * 100, color=BLUE, lw=2, label=f"wines (Gini {stats['gini_wines']:.2f})")
    b.plot([0, 100], [0, 100], color=GRAY, lw=1, ls="--", label="perfect equality")
    b.set_xlabel("Share of catalog wines, least liked first (%)")
    b.set_ylabel("Cumulative share of likes (%)")
    b.set_title("(b) Lorenz curve of likes", loc="left", fontsize=9)
    b.legend(loc="upper left")
    save(fig, "fig1_item_long_tail")


def fig_user_activity(history, questions):
    likes = history[history["Liked"] == 1].groupby("UserID").size()
    ratings = history.groupby("UserID").size()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    bins = np.arange(0.5, 31.5, 1)
    a.hist(likes.clip(upper=30), bins=bins, color=BLUE, rwidth=0.85)
    a.axvline(2.5, color=ORANGE, lw=1.5, ls="--")
    a.text(9, a.get_ylim()[1] * 0.85, "<- question threshold\n     (>= 3 likes)", color=INK, fontsize=8, va="top")
    a.set_xlabel("Liked wines per user before 2020 (30 = 30+)")
    a.set_ylabel("Users")
    a.set_title("(a) User activity", loc="left", fontsize=9)
    groups = ["3-4", "5-6", "7-9", "10+"]
    n_hist = pd.Series([len(q["history"]) for q in questions])
    cut = pd.cut(n_hist, [2, 4, 6, 9, 10_000], labels=groups)
    counts = cut.value_counts().reindex(groups)
    b.bar(groups, counts.to_numpy(), color=BLUE, width=0.6)
    for i, v in enumerate(counts):
        b.text(i, v, f"{v:,}\n({v / len(n_hist):.0%})", ha="center", va="bottom", fontsize=8, color=INK)
    b.set_ylim(0, counts.max() * 1.3)
    b.set_xlabel("Liked wines in history (validation questions)")
    b.set_ylabel("Questions")
    b.set_title("(b) History length of validation users", loc="left", fontsize=9)
    save(fig, "fig2_user_activity")
    return {"ratings_per_user_median": float(ratings.median()),
            "likes_per_user_median": float(likes.median()),
            "users_with_1_like": int((likes == 1).sum()),
            "users_with_lt3_likes_share": round(float((likes < 3).mean()), 4),
            "val_questions_by_history_likes": {k: int(v) for k, v in counts.items()}}


def fig_ratings(history):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    vc = history["Rating"].value_counts().sort_index()
    colors = [ORANGE if r >= 4 else GRAY for r in vc.index]
    a.bar(vc.index.astype(str), vc.to_numpy(), color=colors, width=0.7)
    a.set_xlabel("Rating (orange = liked, >= 4.0)")
    a.set_ylabel("Ratings before 2020")
    a.set_title("(a) Rating distribution", loc="left", fontsize=9)
    yr = history.groupby(history["Date"].dt.year).agg(n=("Liked", "size"), like=("Liked", "mean"))
    b.bar([str(y)[2:] for y in yr.index], yr["n"].to_numpy(), color=BLUE, width=0.6)
    for x, (n, lr) in zip(range(len(yr)), yr.to_numpy()):
        b.text(x, n, f"{lr:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
    b.set_xlabel("Year 20xx (label = share liked)")
    b.set_ylabel("Ratings")
    b.set_title("(b) Ratings per year", loc="left", fontsize=9)
    save(fig, "fig3_ratings")
    return {"rating_counts": {str(k): int(v) for k, v in vc.items()},
            "ratings_by_year": {int(y): int(n) for y, n in yr["n"].items()},
            "like_rate_by_year": {int(y): round(float(v), 3) for y, v in yr["like"].items()}}


def fig_attributes(norm, catalog):
    cat = norm.merge(catalog, on="WineID")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
    for ax, (col, title, top) in zip(axes, [("Type", "(a) Type", 6), ("Country", "(b) Country", 10),
                                            ("PrimaryGrape", "(c) Primary grape", 10)]):
        tab = cat.groupby([col, "PopGroup"]).size().unstack(fill_value=0)
        tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index[:top]][::-1]
        ax.barh(tab.index, tab["head"], color=BLUE, height=0.7, label="head")
        ax.barh(tab.index, tab["tail"], left=tab["head"], color=ORANGE, height=0.7, label="tail")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Catalog wines")
        ax.tick_params(axis="y", labelsize=7)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig4_attributes_head_tail")
    attrs = {}
    for c in ["Type", "Style", "Country", "ABVLevel"]:
        attrs[c] = {str(k): int(v) for k, v in cat[c].value_counts().items()}
    attrs["n_distinct"] = {
        "grapes": len(value_counts_list(cat["Grapes"])),
        "foods_raw": int(len({f for fs in pd.read_csv(ROOT / 'data/dataset/wines.csv')['Harmonize'].map(json.loads) for f in fs})),
        "foods_normalized": len(value_counts_list(cat["Foods"])),
        "food_groups": len(value_counts_list(cat["FoodGroups"])),
        "regions": int(cat["RegionID"].nunique()), "wineries": int(cat["WineryID"].nunique()),
        "countries": int(cat["Country"].nunique())}
    return attrs


# ---------------------------------------------------------------------------
# Hypothesis check inside the history period (no validation/test data):
# for each user with >= 4 liked wines before 2020, hold out the LAST liked
# catalog wine and ask: does it share an attribute with the earlier likes more
# often than a random catalog wine the user has not rated?
# ---------------------------------------------------------------------------
ATTRS = {"Type": lambda r: {r.Type}, "Country": lambda r: {r.Country},
         "Region": lambda r: {r.RegionID}, "Winery": lambda r: {r.WineryID},
         "Grape (any)": lambda r: set(r.Grapes), "Primary grape": lambda r: {r.PrimaryGrape},
         "Food group": lambda r: set(r.FoodGroups), "ABV level": lambda r: {r.ABVLevel},
         "Style / blend": lambda r: {r.Style, r.BlendFamily} - {""}}


def attribute_lift(history, norm, catalog, seed=0):
    rng = np.random.default_rng(seed)
    info = {r.WineID: {k: f(r) for k, f in ATTRS.items()} for r in norm.itertuples(index=False)}
    cat_ids = catalog["WineID"].to_numpy()
    cat_set = set(cat_ids)
    liked = history[history["Liked"] == 1].sort_values(["Date", "WineID"])
    rated = history.groupby("UserID")["WineID"].apply(set)
    hit_t, hit_r, n = {k: 0 for k in ATTRS}, {k: 0 for k in ATTRS}, 0
    for uid, g in liked.groupby("UserID"):
        ids = g["WineID"].tolist()
        if len(ids) < 4 or ids[-1] not in cat_set:
            continue
        ctx, target = ids[:-1], ids[-1]
        pool = [w for w in rng.choice(cat_ids, 40) if w not in rated[uid]]
        if not pool:
            continue
        rand = pool[0]
        n += 1
        for k in ATTRS:
            seen = set().union(*(info[w][k] for w in ctx))
            hit_t[k] += bool(info[target][k] & seen)
            hit_r[k] += bool(info[rand][k] & seen)
    rows = [{"attribute": k, "held_out_next_like": hit_t[k] / n, "random_unrated_wine": hit_r[k] / n,
             "lift": (hit_t[k] / n) / max(hit_r[k] / n, 1e-9)} for k in ATTRS]
    df = pd.DataFrame(rows).sort_values("lift", ascending=False)
    df.to_csv(lineterminator="\n", path_or_buf=OUT / "table_attribute_lift.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    y = np.arange(len(df))[::-1]
    ax.barh(y + 0.2, df["held_out_next_like"] * 100, height=0.38, color=BLUE, label="next liked wine (held out)")
    ax.barh(y - 0.2, df["random_unrated_wine"] * 100, height=0.38, color=GRAY, label="random unrated catalog wine")
    for yy, (t, lift) in zip(y, df[["held_out_next_like", "lift"]].to_numpy()):
        ax.text(t * 100 + 1, yy + 0.2, f"x{lift:.1f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, df["attribute"])
    ax.set_xlabel("Shares >= 1 value with the user's earlier likes (%)")
    ax.set_xlim(0, 112)
    ax.set_title(f"Attribute overlap with past likes (history period, {n:,} users)", loc="left", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig5_attribute_lift")
    return n, df


def tail_connectivity(norm, catalog):
    """How many tail wines share each attribute with at least one head wine?"""
    cat = norm.merge(catalog, on="WineID")
    head = cat[cat["PopGroup"] == "head"]
    tail = cat[cat["PopGroup"] == "tail"]
    checks = {"Winery": "WineryID", "Region": "RegionID", "Country": "Country",
              "Type": "Type", "Primary grape": "PrimaryGrape"}
    out = {}
    for name, col in checks.items():
        out[name] = float(tail[col].isin(set(head[col])).mean())
    head_grapes = set().union(*head["Grapes"])
    out["Any grape"] = float(tail["Grapes"].map(lambda g: bool(set(g) & head_grapes)).mean())
    head_type_country = set(zip(head["Type"], head["Country"]))
    out["Type + Country"] = float(pd.Series(list(zip(tail["Type"], tail["Country"]))).isin(head_type_country).mean())
    head_type_grape = set(zip(head["Type"], head["PrimaryGrape"]))
    out["Type + primary grape"] = float(pd.Series(list(zip(tail["Type"], tail["PrimaryGrape"]))).isin(head_type_grape).mean())

    s = pd.Series(out).sort_values()
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.barh(s.index, s.to_numpy() * 100, color=ORANGE, height=0.6)
    for i, v in enumerate(s):
        ax.text(v * 100 + 1, i, f"{v:.0%}", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, 112)
    ax.set_xlabel(f"Tail wines sharing the value with >= 1 head wine (%, n={len(tail)})")
    ax.set_title("Can attributes link tail wines to popular ones?", loc="left", fontsize=9)
    save(fig, "fig6_tail_connectivity")
    pd.DataFrame({"attribute": s.index, "share_of_tail_wines": s.values}).to_csv(lineterminator="\n", path_or_buf=
        OUT / "table_tail_connectivity.csv", index=False, float_format="%.4f")
    return out


def tail_rating_quality(history, catalog):
    """Are tail wines worse, or just less seen? (history ratings only)"""
    h = history.merge(catalog[["WineID", "PopGroup"]], on="WineID")
    g = h.groupby("PopGroup").agg(ratings=("Rating", "size"), mean_rating=("Rating", "mean"),
                                  like_rate=("Liked", "mean"))
    return {k: {c: round(float(v), 4) for c, v in row.items()} for k, row in g.iterrows()}


def user_type_consistency(history, norm):
    """Share of a user's likes that are their most-liked Type (users >= 3 likes)."""
    t = dict(zip(norm["WineID"], norm["Type"]))
    c = dict(zip(norm["WineID"], norm["Country"]))
    liked = history[history["Liked"] == 1]
    res = {}
    for name, m in [("Type", t), ("Country", c)]:
        s = liked.assign(v=liked["WineID"].map(m)).groupby("UserID")["v"].agg(
            lambda x: x.value_counts().iloc[0] / len(x) if len(x) >= 3 else np.nan).dropna()
        res[name] = {"users": int(len(s)), "mean_share_of_top_value": round(float(s.mean()), 4),
                     "users_with_single_value": round(float((s == 1).mean()), 4)}
    return res


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    history, catalog, norm = load_history(), load_catalog(), normalize_wines()
    val_q = load_questions("val")  # questions only: history lengths, never answers
    hist_stats = json.loads((ROOT / "data/dataset/stats.json").read_text())
    s = {"gini_wines": hist_stats["catalog"]["gini_history_likes"]}

    summary = {"source": "history.csv (before 2020), wines.csv, catalog.csv; val questions for history length only"}
    summary["basic"] = {k: hist_stats["history"][k] for k in ("ratings", "likes", "like_rate", "users", "wines", "sparsity")}
    likes_matrix_density = hist_stats["history"]["likes"] / (hist_stats["history"]["users"] * len(catalog))
    summary["basic"]["like_matrix_sparsity_catalog"] = round(1 - likes_matrix_density, 5)
    fig_long_tail(catalog, s)
    summary["long_tail"] = hist_stats["catalog"]
    summary["tail_vs_head_rating_quality"] = tail_rating_quality(history, catalog)
    summary["users"] = fig_user_activity(history, val_q)
    summary["ratings"] = fig_ratings(history)
    summary["attributes"] = fig_attributes(norm, catalog)
    n_users, lift = attribute_lift(history, norm, catalog)
    summary["attribute_lift"] = {"users": n_users, "table": lift.round(4).to_dict(orient="records")}
    summary["tail_connectivity"] = {k: round(v, 4) for k, v in tail_connectivity(norm, catalog).items()}
    summary["user_consistency"] = user_type_consistency(history, norm)
    summary["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

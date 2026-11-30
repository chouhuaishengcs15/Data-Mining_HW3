"""P2 data processing: wine attributes -> normalized attributes, knowledge graph
triples, item feature vectors, and wine knowledge cards.

Inputs (only these three, all from data/dataset/, so nothing after 2019 leaks in):
    wines.csv    wine attributes (P1 already dropped Body/Acidity/Vintages)
    history.csv  ratings before 2020   (only for popularity stats and user profiles)
    catalog.csv  recommendable wines, history likes, head/tail

Two processing variants are built so that P3/P4 can keep the model fixed and
change only the data processing:
    "raw"        one-hot of the raw columns as they are (no processing)
    "processed"  our processing: normalized foods, hierarchy (food group, blend
                 family, region -> country, ABV level), IDF weighting and
                 per-field balancing

Everything here is deterministic (no randomness, no LLM).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from load_data import load_catalog, load_history, load_wines  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Attribute normalization
# ---------------------------------------------------------------------------
# Harmonize has 46 raw values; 20 of them appear on fewer than 5 wines and
# several are synonyms or sub-cases of a frequent value. Exact synonyms are
# merged; everything is also mapped to one of 8 food groups so that rare
# values still connect to other wines.
FOOD_SYNONYM = {
    "Chicken": "Poultry", "Duck": "Poultry",
    "Seafood": "Shellfish", "Fish": "Lean Fish", "Codfish": "Lean Fish",
    "Cold Cuts": "Cured Meat", "Ham": "Cured Meat",
    "Dessert": "Sweet Dessert", "Cake": "Sweet Dessert",
    "Cheese": "Cheese (general)",
}
FOOD_GROUP = {
    "Red & Game Meat": ["Beef", "Lamb", "Game Meat", "Veal", "Barbecue", "Grilled"],
    "Pork & Poultry": ["Pork", "Poultry"],
    "Fish & Seafood": ["Shellfish", "Rich Fish", "Lean Fish"],
    "Cheese": ["Maturated Cheese", "Hard Cheese", "Soft Cheese", "Goat Cheese",
               "Blue Cheese", "Cheese (general)"],
    "Starters & Snacks": ["Cured Meat", "Appetizer", "Snack", "Aperitif", "French Fries"],
    "Vegetarian & Pasta": ["Vegetarian", "Pasta", "Mushrooms", "Salad", "Pizza",
                           "Tomato Dishes", "Risotto", "Light Stews", "Soufflé"],
    "Spicy Food": ["Spicy Food"],
    "Dessert & Fruit": ["Sweet Dessert", "Fruit Dessert", "Fruit", "Chocolate", "Cream"],
}
FOOD_TO_GROUP = {f: g for g, foods in FOOD_GROUP.items() for f in foods}

# ABV levels (cut points chosen from the wine-only distribution: median 13%,
# fortified wines start around 15-16%). No interaction data is used.
ABV_BINS = [(11.0, "light (<11%)"), (12.5, "medium-light (11-12.5%)"),
            (14.0, "medium (12.5-14%)"), (16.0, "full (14-16%)"),
            (float("inf"), "fortified/spirit (>=16%)")]


def abv_level(x):
    for cut, name in ABV_BINS:
        if x < cut:
            return name
    return ABV_BINS[-1][1]


def split_elaborate(s):
    """'Assemblage/Bordeaux Red Blend' -> ('Assemblage', 'Bordeaux Red Blend')."""
    kind, _, detail = s.partition("/")
    return kind, (detail if kind == "Assemblage" and detail != "Blend" else None)


def normalize_wines(wines=None):
    """One row per wine with cleaned, hierarchical attributes (lists are lists)."""
    w = load_wines() if wines is None else wines.copy()
    foods = w["Harmonize"].map(
        lambda fs: sorted({FOOD_SYNONYM.get(f, f) for f in fs}))
    unknown = {f for fs in foods for f in fs} - set(FOOD_TO_GROUP)
    if unknown:
        raise ValueError(f"food without a group: {sorted(unknown)}")
    out = pd.DataFrame({
        "WineID": w["WineID"],
        "WineName": w["WineName"],
        "Type": w["Type"],
        "Style": w["Elaborate"].map(lambda s: split_elaborate(s)[0]),
        # "" when there is no named blend family (varietals, generic blends)
        "BlendFamily": w["Elaborate"].map(lambda s: split_elaborate(s)[1] or ""),
        "Grapes": w["Grapes"].map(lambda g: sorted(set(g))),
        "PrimaryGrape": w["Grapes"].map(lambda g: g[0]),
        "Foods": foods,
        "FoodGroups": foods.map(lambda fs: sorted({FOOD_TO_GROUP[f] for f in fs})),
        "ABV": w["ABV"],
        "ABVLevel": w["ABV"].map(abv_level),
        "Country": w["Country"],
        "RegionID": w["RegionID"],
        "RegionName": w["RegionName"],
        "WineryID": w["WineryID"],
        "WineryName": w["WineryName"],
    })
    return out.sort_values("WineID").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Knowledge graph triples
# ---------------------------------------------------------------------------
def ent(kind, value):
    return f"{kind}:{value}"


def build_kg(norm):
    """(head, relation, tail) triples. Entities are typed strings, e.g. wine:100001."""
    t = []
    for r in norm.itertuples(index=False):
        wine = ent("wine", r.WineID)
        t.append((wine, "has_type", ent("type", r.Type)))
        t.append((wine, "has_style", ent("style", r.Style)))
        if r.BlendFamily:
            t.append((wine, "blend_family", ent("blend", r.BlendFamily)))
        for g in r.Grapes:
            t.append((wine, "made_from", ent("grape", g)))
        for f in r.Foods:
            t.append((wine, "pairs_with", ent("food", f)))
        t.append((wine, "abv_level", ent("abv", r.ABVLevel)))
        t.append((wine, "made_by", ent("winery", r.WineryID)))
        t.append((wine, "from_region", ent("region", r.RegionID)))
    # schema-level (non-wine) triples: hierarchy that lets rare values connect
    regions = norm.drop_duplicates("RegionID")
    for r in regions.itertuples(index=False):
        t.append((ent("region", r.RegionID), "in_country", ent("country", r.Country)))
    wineries = norm.drop_duplicates("WineryID")
    for r in wineries.itertuples(index=False):
        t.append((ent("winery", r.WineryID), "located_in", ent("region", r.RegionID)))
    for f in sorted({f for fs in norm["Foods"] for f in fs}):
        t.append((ent("food", f), "in_food_group", ent("foodgroup", FOOD_TO_GROUP[f])))
    kg = pd.DataFrame(t, columns=["head", "relation", "tail"]).drop_duplicates()
    return kg.reset_index(drop=True)


def entity_names(norm):
    """Readable names for region / winery ids (for cards and case studies)."""
    names = {}
    for r in norm.itertuples(index=False):
        names[ent("wine", r.WineID)] = r.WineName
        names[ent("region", r.RegionID)] = r.RegionName
        names[ent("winery", r.WineryID)] = r.WineryName
    return names


# ---------------------------------------------------------------------------
# 3. Item feature vectors (content representation for CF / hybrid / GNN models)
# ---------------------------------------------------------------------------
# field -> how a wine's values are listed. Each field gets total weight 1 before
# IDF and field weights, so a 9-grape blend does not outweigh a 1-grape wine.
RAW_FIELDS = {
    "type": lambda w: [w.Type],
    "elaborate": lambda w: [w.Elaborate],
    "grape": lambda w: list(w.Grapes),
    "harmonize": lambda w: list(w.Harmonize),
    "abv": lambda w: [str(w.ABV)],
    "country": lambda w: [w.Country],
    "region": lambda w: [str(w.RegionID)],
    "winery": lambda w: [str(w.WineryID)],
}
PROCESSED_FIELDS = {
    "type": lambda w: [w.Type],
    "style": lambda w: [w.Style] + ([w.BlendFamily] if w.BlendFamily else []),
    "grape": lambda w: list(w.Grapes),
    "food": lambda w: list(w.Foods),
    "foodgroup": lambda w: list(w.FoodGroups),
    "abv": lambda w: [w.ABVLevel],
    "country": lambda w: [w.Country],
    "region": lambda w: [str(w.RegionID)],
    "winery": lambda w: [str(w.WineryID)],
}
# Default field weights for the processed variant. Starting point only; P3 may
# tune them on the VALIDATION set (see validate_features.py), never on test.
DEFAULT_WEIGHTS = {"type": 1.0, "style": 0.5, "grape": 1.0, "food": 0.5,
                   "foodgroup": 0.5, "abv": 0.5, "country": 1.0, "region": 1.0,
                   "winery": 1.0}


def item_features(variant="processed", weights=None, wines=None):
    """Return (X, wine_ids, vocab).

    X        float32 array [n_wines, n_features], rows L2-normalized
    wine_ids WineID for each row (all 1,007 wines, sorted)
    vocab    list of "field=value" feature names
    """
    if variant == "raw":
        table = load_wines() if wines is None else wines
        fields, weights, use_idf, balance = RAW_FIELDS, {}, False, False
    elif variant == "processed":
        table = normalize_wines(wines)
        fields, use_idf, balance = PROCESSED_FIELDS, True, True
        weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    else:
        raise ValueError("variant must be 'raw' or 'processed'")

    rows = []
    for w in table.itertuples(index=False):
        rows.append({f: sorted(set(get(w))) for f, get in fields.items()})
    vocab = sorted({f"{f}={v}" for r in rows for f, vs in r.items() for v in vs})
    col = {name: j for j, name in enumerate(vocab)}
    X = np.zeros((len(rows), len(vocab)), dtype=np.float64)
    for i, r in enumerate(rows):
        for f, vs in r.items():
            for v in vs:
                X[i, col[f"{f}={v}"]] = (1.0 / len(vs)) if balance else 1.0
    if use_idf:  # smooth IDF over wines; rare shared values are more telling
        df = (X > 0).sum(axis=0)
        X *= np.log((1 + len(rows)) / (1 + df)) + 1.0
    if weights:
        fw = np.array([weights.get(name.split("=", 1)[0], 1.0) for name in vocab])
        X *= np.sqrt(fw)  # sqrt so that dot products scale by the field weight
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X.astype(np.float32), table["WineID"].to_numpy(), vocab


# ---------------------------------------------------------------------------
# 4. History-only item statistics and user profiles
# ---------------------------------------------------------------------------
def item_stats(history=None):
    """Per-wine stats from ratings BEFORE 2020 only."""
    h = load_history() if history is None else history
    g = h.groupby("WineID")
    s = pd.DataFrame({"HistRatings": g.size(), "HistLikes": g["Liked"].sum(),
                      "HistMeanRating": g["Rating"].mean().round(3)})
    s["HistLikeRate"] = (s["HistLikes"] / s["HistRatings"]).round(3)
    return s.reset_index()


def user_profile(liked_ids, X, wine_ids, recency=0.0):
    """Mean item vector of the liked wines (q['history'], oldest first).

    recency > 0 gives newer likes more weight: weight_i = exp(recency * i / n).
    Returns an L2-normalized vector; score candidates with X[cand] @ profile.
    """
    pos = {w: i for i, w in enumerate(wine_ids)}
    idx = [pos[w] for w in liked_ids]
    n = len(idx)
    wts = np.exp(recency * np.arange(n) / max(n - 1, 1)) if recency else np.ones(n)
    p = (X[idx] * wts[:, None]).sum(axis=0)
    return p / max(np.linalg.norm(p), 1e-12)


# ---------------------------------------------------------------------------
# 5. Wine knowledge cards (text, for an LLM or text-embedding method)
# ---------------------------------------------------------------------------
def wine_card(r, stats_row=None):
    """Template-generated card: every line comes straight from the data."""
    lines = [f"# {r.WineName} (WineID {r.WineID})",
             f"Type: {r.Type} · {r.Style}" + (f" ({r.BlendFamily})" if r.BlendFamily else ""),
             f"Grapes: {', '.join(r.Grapes)}",
             f"Origin: {r.RegionName}, {r.Country} · Winery: {r.WineryName}",
             f"Alcohol: {r.ABV:g}% · level: {r.ABVLevel}",
             f"Pairs with: {', '.join(r.Foods)} [groups: {', '.join(r.FoodGroups)}]"]
    if stats_row is not None:
        lines.append(f"Before 2020: {int(stats_row.HistLikes)} likes / "
                     f"{int(stats_row.HistRatings)} ratings, mean {stats_row.HistMeanRating:.2f}")
    return "\n".join(lines)


def to_json_lists(df, cols):
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: json.dumps(v, ensure_ascii=False))
    return out


def value_counts_list(series):
    return Counter(v for vs in series for v in vs)


# ---------------------------------------------------------------------------
# 6. Loaders for the files written by build_features.py (for P3 / P4 / P5)
# ---------------------------------------------------------------------------
PROCESSED = Path(__file__).resolve().parent / "processed"


def load_item_features(variant="processed"):
    """(X, wine_ids, vocab) from EDA/processed/item_features_<variant>.npz."""
    z = np.load(PROCESSED / f"item_features_{variant}.npz", allow_pickle=False)
    return z["X"], z["wine_ids"], z["vocab"].tolist()


def load_kg():
    return pd.read_csv(PROCESSED / "kg_triples.tsv", sep="\t")


def load_normalized_wines():
    w = pd.read_csv(PROCESSED / "wines_normalized.csv")
    for c in ("Grapes", "Foods", "FoodGroups"):
        w[c] = w[c].map(json.loads)
    w["BlendFamily"] = w["BlendFamily"].fillna("")
    return w


def load_cards():
    """WineID -> knowledge card text."""
    with open(PROCESSED / "wine_cards.jsonl", encoding="utf-8") as f:
        return {r["WineID"]: r["card"] for r in map(json.loads, f)}

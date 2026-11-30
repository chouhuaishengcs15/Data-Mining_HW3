"""Build every processed file for the main method (P2 -> P3/P4/P5).

Reads only data/dataset/{wines,history,catalog}.csv. Writes EDA/processed/:

    wines_normalized.csv          cleaned + hierarchical attributes (1,007 wines)
    kg_triples.tsv                knowledge graph (head, relation, tail)
    kg_stats.json                 entity / relation counts
    item_features_processed.npz   X [1007 x d], wine_ids, vocab  (our processing)
    item_features_raw.npz         X [1007 x d], wine_ids, vocab  (no processing)
    item_stats.csv                per-wine stats from ratings before 2020
    wine_cards.jsonl              template text card per wine (for LLM / text use)
    example_before_after.md       one wine before and after processing
    cost_log.json                 wall time and size of every step

Deterministic: running it twice gives identical files.
Usage (repo root):  python EDA/build_features.py
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wine_kg import (PROCESSED, build_kg, entity_names, item_features,  # noqa: E402
                     item_stats, load_catalog, load_history, load_wines,
                     normalize_wines, to_json_lists, wine_card)

COST = []


def step(name):
    """Context manager that records wall time of a build step."""
    class _S:
        def __enter__(self):
            self.t = time.perf_counter()

        def __exit__(self, *exc):
            COST.append({"step": name, "seconds": round(time.perf_counter() - self.t, 3)})
    return _S()


def choose_example(norm, catalog):
    """A tail blend whose raw food list has a synonym -> shows every processing step."""
    from wine_kg import FOOD_SYNONYM
    raw = load_wines().set_index("WineID")
    tail = set(catalog.loc[catalog["PopGroup"] == "tail", "WineID"])
    for r in norm.itertuples(index=False):
        if (r.WineID in tail and r.BlendFamily and len(r.Grapes) >= 2
                and set(raw.loc[r.WineID, "Harmonize"]) & set(FOOD_SYNONYM)):
            return r.WineID
    return int(catalog.loc[catalog["PopGroup"] == "tail", "WineID"].iloc[0])


def example_markdown(wid, norm, kg, names, stats, cards):
    raw = load_wines().set_index("WineID").loc[wid]
    n = norm.set_index("WineID").loc[wid]
    X, ids, vocab = item_features("processed")
    xr, _, vr = item_features("raw")
    i = int(np.where(ids == wid)[0][0])
    nz = sorted(((vocab[j], float(X[i, j])) for j in np.nonzero(X[i])[0]), key=lambda t: -t[1])
    nzr = [vr[j] for j in np.nonzero(xr[i])[0]]
    triples = kg[kg["head"] == f"wine:{wid}"]
    hier = kg[kg["head"].isin(set(triples["tail"]))]
    st = stats.set_index("WineID").loc[wid] if wid in set(stats["WineID"]) else None

    def nm(e):
        return f"{e} ({names[e]})" if e in names else e

    out = [f"# Processing example: WineID {wid}", "",
           "## Before (P1 cleaned `data/dataset/wines.csv`)", "", "| column | value |", "|---|---|"]
    for c, v in raw.items():
        out.append(f"| {c} | {v} |")
    out += ["", "## After step 1: normalized attributes (`wines_normalized.csv`)", "",
            "| column | value | what changed |", "|---|---|---|",
            f"| Type | {n.Type} | unchanged |",
            f"| Style | {n.Style} | split from `Elaborate` |",
            f"| BlendFamily | {n.BlendFamily} | split from `Elaborate` (empty for varietals / generic blends) |",
            f"| Grapes | {', '.join(n.Grapes)} | de-duplicated |",
            f"| PrimaryGrape | {n.PrimaryGrape} | first listed grape |",
            f"| Foods | {', '.join(n.Foods)} | synonyms merged (46 -> 37 values) |",
            f"| FoodGroups | {', '.join(n.FoodGroups)} | new: 8 food groups |",
            f"| ABVLevel | {n.ABVLevel} | new: 5 levels from ABV {n.ABV}% |",
            f"| Country / Region / Winery | {n.Country} / {n.RegionName} / {n.WineryName} | kept as IDs + hierarchy |",
            "", f"## After step 2: knowledge graph triples ({len(triples)} wine triples + {len(hier)} hierarchy triples)", "",
            "```"]
    out += [f"({nm(h)}, {r}, {nm(t)})" for h, r, t in triples.itertuples(index=False)]
    out += ["# hierarchy reached from this wine"]
    out += [f"({nm(h)}, {r}, {nm(t)})" for h, r, t in hier.itertuples(index=False)]
    out += ["```", "", f"## After step 3: feature vector ({len(nz)} non-zero of {len(vocab)} dims, L2-normalized)", "",
            "Processed variant (field-balanced, IDF-weighted):", "", "| feature | weight |", "|---|---:|"]
    out += [f"| `{f}` | {w:.3f} |" for f, w in nz]
    out += ["", f"Raw variant for comparison ({len(nzr)} non-zero of {len(vr)} dims, every value weight 1 before L2): "
            + ", ".join(f"`{f}`" for f in nzr), "",
            "## After step 4: knowledge card (`wine_cards.jsonl`)", "", "```", cards[wid], "```", ""]
    if st is not None:
        out += [f"History-only stats: {int(st.HistRatings)} ratings, {int(st.HistLikes)} likes, "
                f"like rate {st.HistLikeRate:.2f} (computed from ratings before 2020).", ""]
    return "\n".join(out)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    t_all = time.perf_counter()
    PROCESSED.mkdir(exist_ok=True)
    with step("load P1 dataset (wines, history, catalog)"):
        history, catalog = load_history(), load_catalog()

    with step("normalize attributes"):
        norm = normalize_wines()
    # lineterminator / newline="\n" everywhere: identical bytes on Windows and macOS
    to_json_lists(norm, ["Grapes", "Foods", "FoodGroups"]).to_csv(
        PROCESSED / "wines_normalized.csv", index=False, encoding="utf-8", lineterminator="\n")

    with step("build knowledge graph"):
        kg = build_kg(norm)
    kg.to_csv(PROCESSED / "kg_triples.tsv", sep="\t", index=False, encoding="utf-8", lineterminator="\n")
    kg_stats = {
        "triples": int(len(kg)),
        "entities": int(len(set(kg["head"]) | set(kg["tail"]))),
        "relations": {k: int(v) for k, v in kg["relation"].value_counts().items()},
        "entities_by_kind": {k: int(v) for k, v in
                             __import__("pandas").Series(sorted(set(kg["head"]) | set(kg["tail"])))
                             .str.split(":").str[0].value_counts().items()},
    }
    (PROCESSED / "kg_stats.json").write_text(json.dumps(kg_stats, indent=2) + "\n", encoding="utf-8", newline="\n")

    for variant in ("processed", "raw"):
        with step(f"item features ({variant})"):
            X, ids, vocab = item_features(variant)
        np.savez_compressed(PROCESSED / f"item_features_{variant}.npz", X=X, wine_ids=ids,
                            vocab=np.array(vocab, dtype=str))

    with step("item stats from history"):
        stats = item_stats(history)
    stats.to_csv(lineterminator="\n", path_or_buf=PROCESSED / "item_stats.csv", index=False)

    with step("wine knowledge cards"):
        st = stats.set_index("WineID")
        cards = {int(r.WineID): wine_card(r, st.loc[r.WineID] if r.WineID in st.index else None)
                 for r in norm.itertuples(index=False)}
    with open(PROCESSED / "wine_cards.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for wid, c in cards.items():
            f.write(json.dumps({"WineID": wid, "card": c}, ensure_ascii=False) + "\n")

    wid = choose_example(norm, catalog)
    (PROCESSED / "example_before_after.md").write_text(
        example_markdown(wid, norm, kg, entity_names(norm), stats, cards), encoding="utf-8", newline="\n")

    files = sorted(p for p in PROCESSED.iterdir() if p.is_file() and p.name != "cost_log.json")
    card_words = [len(c.split()) for c in cards.values()]
    cost = {
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "steps": COST,
        "money_usd": 0, "llm_tokens": 0, "gpu": "none",
        "machine": f"{platform.system()} {platform.release()}, {platform.processor() or platform.machine()}, Python {platform.python_version()}",
        "card_length_words_mean_max": [round(float(np.mean(card_words)), 1), int(max(card_words))],
        "outputs": {p.name: {"bytes": p.stat().st_size, "sha256_16": sha(p)} for p in files},
        "note": "Wall time on one CPU core; no LLM or paid API is used. Times vary by machine.",
    }
    (PROCESSED / "cost_log.json").write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"kg": kg_stats, "cost": cost}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

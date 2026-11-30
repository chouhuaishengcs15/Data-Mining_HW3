"""Checks for the P2 processed files: leakage, consistency, determinism.

Usage (repo root):  python EDA/check_features.py      (exit code 1 on failure)
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wine_kg import (PROCESSED, ROOT, item_stats, load_catalog, load_cards,  # noqa: E402
                     load_history, load_item_features, load_kg, load_normalized_wines)

FAILS = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def digest():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PROCESSED.iterdir()) if p.is_file() and p.name != "cost_log.json"}


def main():
    history, catalog = load_history(), load_catalog()
    norm = load_normalized_wines()
    kg = load_kg()

    # --- leakage -----------------------------------------------------------
    srcs = "\n".join((HERE / f).read_text(encoding="utf-8") for f in ("wine_kg.py", "build_features.py"))
    check("build code never reads answers or source/ (only history, wines, catalog)",
          "load_answers" not in srcs and "source/" not in srcs and "_answers" not in srcs)
    check("history used for stats ends before 2020", history["Date"].max() < pd.Timestamp("2020-01-01"))
    st = pd.read_csv(PROCESSED / "item_stats.csv")
    check("item_stats.csv equals stats recomputed from history.csv",
          st.equals(item_stats(history).astype(st.dtypes.to_dict())))
    cat_likes = catalog.set_index("WineID")["HistoryLikes"]
    s2 = st.set_index("WineID").loc[cat_likes.index, "HistLikes"]
    check("history likes match P1 catalog.csv", bool((s2.to_numpy() == cat_likes.to_numpy()).all()))
    check("no Body / Acidity / Vintages anywhere in processed data",
          not any(k in " ".join(norm.columns) for k in ("Body", "Acidity", "Vintage"))
          and not kg["relation"].str.contains("body|acid|vintage", case=False).any())

    # --- consistency -------------------------------------------------------
    for v in ("processed", "raw"):
        X, ids, vocab = load_item_features(v)
        check(f"[{v}] one row per wine, sorted", len(ids) == 1007 and bool((np.diff(ids) > 0).all()))
        check(f"[{v}] rows are unit length", bool(np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)))
        check(f"[{v}] no NaN / negative", bool(np.isfinite(X).all() and (X >= 0).all()))
        check(f"[{v}] every catalog wine has features", set(catalog["WineID"]) <= set(ids.tolist()))
    wines_in_kg = set(kg.loc[kg["head"].str.startswith("wine:"), "head"].str[5:].astype(int))
    check("every wine is in the KG", wines_in_kg == set(norm["WineID"]))
    check("every wine has type, region, winery triples",
          all((kg["relation"] == r).sum() == len(norm) for r in ("has_type", "from_region", "made_by")))
    check("every region maps to exactly one country",
          kg[kg["relation"] == "in_country"]["head"].is_unique)
    cards = load_cards()
    check("one card per wine", set(cards) == set(norm["WineID"]))
    check("card facts match normalized data (type, country, ABV)", all(
        f"Type: {r.Type}" in cards[r.WineID] and r.Country in cards[r.WineID]
        and f"{r.ABV:g}%" in cards[r.WineID] for r in norm.itertuples(index=False)))

    # --- determinism -------------------------------------------------------
    before = digest()
    subprocess.run([sys.executable, str(HERE / "build_features.py")], check=True,
                   stdout=subprocess.DEVNULL, cwd=ROOT)
    check("rebuilding gives byte-identical files", digest() == before)

    print(f"\n{len(FAILS)} failed" if FAILS else "\nall checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

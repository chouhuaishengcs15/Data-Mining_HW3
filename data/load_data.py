"""Shared loader. Use this instead of re-implementing the candidate rule.

    import sys; sys.path.insert(0, "data")
    from load_data import load_history, load_wines, load_catalog, load_questions

    for q in load_questions("val"):
        q["history"]     # wines the user liked before 2020, oldest first (model input)
        q["candidates"]  # wines to rank: the same list, in the same order, for all methods

load_answers() is ONLY for the scoring code (P4) and the final analysis (P5).
Do not open the test answers until every design decision is locked.
"""
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "dataset"


def _jsonl(name):
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_history():
    """Every rating before 2020. The only interactions allowed for training."""
    return pd.read_csv(DATA / "history.csv", parse_dates=["Date"])


def load_wines():
    """Wine attributes. Grapes and Harmonize become Python lists."""
    w = pd.read_csv(DATA / "wines.csv")
    for c in ("Grapes", "Harmonize"):
        w[c] = w[c].map(json.loads)
    return w


def load_catalog():
    """Recommendable wines, with history popularity and head/tail group."""
    return pd.read_csv(DATA / "catalog.csv")


def load_questions(split):
    """split is 'val' or 'test'. Adds the candidate list: catalog - exclude."""
    items = load_catalog()["WineID"].tolist()  # sorted by WineID
    questions = _jsonl(f"{split}_questions.jsonl")
    for q in questions:
        seen = set(q["exclude"])
        q["candidates"] = [w for w in items if w not in seen]
    return questions


def load_answers(split):
    """question_id -> WineID. Scoring and final analysis only."""
    return {r["question_id"]: r["answer"] for r in _jsonl(f"{split}_answers.jsonl")}

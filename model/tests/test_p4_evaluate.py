"""Unit tests for P4 format checker (p4_check.py) and evaluator (p4_evaluate.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

MODEL_DIR = Path(__file__).resolve().parents[1]
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import p4_check  # noqa: E402
import p4_evaluate  # noqa: E402


def test_rank_candidates_tie_break_and_quantization():
    wine_ids = np.array([300, 100, 200, 400])
    scores = np.array([0.5 + 1e-12, 0.5, 0.5 - 1e-12, 0.8])
    ranked_ids, _ = p4_check.rank_candidates(scores, wine_ids, decimals=9)
    assert ranked_ids.tolist() == [400, 100, 200, 300]


def test_rank_candidates_rejects_nan():
    with pytest.raises(ValueError):
        p4_check.rank_candidates(np.array([0.1, np.nan]), np.array([1, 2]))


def test_check_ranking_records_rejects_bad_permutation():
    specs = {
        "n": 1,
        "qids": ["val_00001"],
        "cand_sets": [{10, 20, 30}],
    }
    bad_dup = [{"question_id": "val_00001", "model": "M", "n_candidates": 3, "ranked_wine_ids": [10, 10, 20]}]
    with pytest.raises(ValueError):
        p4_check.check_ranking_records(bad_dup, specs)

    bad_set = [{"question_id": "val_00001", "model": "M", "n_candidates": 3, "ranked_wine_ids": [10, 20, 99]}]
    with pytest.raises(ValueError):
        p4_check.check_ranking_records(bad_set, specs)

    good = [{"question_id": "val_00001", "model": "M", "n_candidates": 3, "ranked_wine_ids": [20, 10, 30]}]
    name, n_q = p4_check.check_ranking_records(good, specs)
    assert name == "M" and n_q == 1


def test_extract_ranks_and_topk():
    ctx = {
        "n": 1,
        "qids": ["val_00001"],
        "ans_ids": np.array([10]),
        "cand_sets": [{10, 20, 30}],
    }
    good = [{"question_id": "val_00001", "model": "M", "n_candidates": 3, "ranked_wine_ids": [20, 10, 30]}]
    name, ranks, topk = p4_evaluate.extract_ranks_and_topk(good, ctx)
    assert name == "M"
    assert ranks.tolist() == [2]
    assert topk == [[20, 10, 30]]


def test_per_question_metrics_exact():
    ranks = np.array([1, 2, 10, 11])
    m = p4_evaluate.per_question_metrics(ranks)
    assert m["HR@10"].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert np.allclose(m["NDCG@10"], [1.0, 1.0 / np.log2(3.0), 1.0 / np.log2(11.0), 0.0])
    assert np.allclose(m["MRR"], [1.0, 0.5, 0.1, 1.0 / 11.0])
    assert np.allclose(m["MRR@10"], [1.0, 0.5, 0.1, 0.0])


def test_test_split_locked_by_default():
    with pytest.raises(PermissionError):
        p4_evaluate.load_eval_context(split="test", allow_test=False)


def test_paired_bootstrap_and_holm():
    x = np.array([1.0] * 50 + [0.0] * 50)
    y = np.array([0.0] * 100)
    res = p4_evaluate.paired_bootstrap(x, y, n_boot=500, seed=0)
    assert res["diff"] == pytest.approx(0.5)
    assert res["ci95_low"] > 0.3
    assert res["p_boot"] < 0.01

    adj, sig = p4_evaluate.holm_bonferroni([0.001, 0.03, 0.20], alpha=0.05)
    assert adj == pytest.approx([0.003, 0.06, 0.20])
    assert sig == [True, False, False]

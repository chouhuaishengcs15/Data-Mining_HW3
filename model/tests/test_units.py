"""Hand-computed examples from the study notes (Stage 2, 3, 4-5) and small unit checks."""
import numpy as np
import pytest
import scipy.sparse as sp

import collaborative
import content
import evaluate
import hybrid


def test_item_cf_stage3_example():
    R = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1], [0, 0, 1, 0, 1]], dtype=float)
    S = collaborative.item_similarity(sp.csr_matrix(R))
    f = collaborative.cf_scores(S, np.array([0, 1, 2]), np.array([3, 4]))
    assert f == pytest.approx([0.544331, 0.272166], abs=1e-6)


def test_item_cf_zero_column_has_zero_similarity():
    R = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 0]], dtype=float))
    S = collaborative.item_similarity(R)
    assert np.isfinite(S).all() and (S[2] == 0).all() and (S[:, 2] == 0).all()


def test_content_stage2_example():
    hist = np.array([[1, 0, 1, 0, 1, 0, 0], [1, 0, 1, 0, 0, 1, 0], [0, 1, 1, 0, 1, 0, 0]], dtype=float)
    cand = np.array([[1, 0, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 0, 1, 0],
                     [1, 0, 0, 1, 0, 0, 1], [0, 1, 0, 1, 0, 0, 1]], dtype=float)
    X = np.vstack([hist, cand])
    X /= np.linalg.norm(X, axis=1, keepdims=True)   # item rows are L2-normalized, as in P2
    s = content.content_scores(X, np.arange(3), np.arange(3, 8))
    assert s == pytest.approx([0.92717265, 0.79471941, 0.66226618, 0.26490647, 0.13245324], abs=1e-7)


def test_fusion_stage45_example():
    C, F, P = np.array([.9, .7, .5]), np.array([.3, .5, .1]), hybrid.log_popularity([9, 99, 1])
    n = [hybrid.minmax(x) for x in (C, F, P)]
    assert n[1][0] == pytest.approx(0.5) and n[2][0] == pytest.approx(0.4114, abs=1e-4)
    s = hybrid.fuse(*n, (6, 3, 1))
    assert s == pytest.approx([0.7911, 0.7, 0.0], abs=1e-4)
    ids = np.array([105, 106, 107])
    assert ids[hybrid.rank_order(s, ids)].tolist() == [105, 106, 107]
    s2 = hybrid.fuse(*n, (3, 3, 4))
    assert s2 == pytest.approx([0.6146, 0.85, 0.0], abs=1e-4)
    assert ids[hybrid.rank_order(s2, ids)].tolist() == [106, 105, 107]


def test_minmax_constant_scores_become_zero():
    s = np.full(5, 0.37)
    out = hybrid.minmax(s)
    assert (out == 0).all() and np.isfinite(out).all()
    S = np.array([[0.37, 0.37, 0.37, 9.0], [1.0, 2.0, 3.0, 9.0]])
    valid = np.array([[True, True, True, False], [True, True, True, False]])
    M = hybrid.minmax_rows(S, valid)
    assert (M[0] == 0).all() and np.isfinite(M).all()
    assert M[1].tolist() == [0.0, 0.5, 1.0, 0.0]      # the excluded 9.0 does not set the max


def test_minmax_rows_matches_single_question():
    rng = np.random.default_rng(1)
    S = rng.random((4, 30))
    valid = rng.random((4, 30)) > 0.2
    M = hybrid.minmax_rows(S, valid)
    for i in range(4):
        assert np.array_equal(M[i, valid[i]], hybrid.minmax(S[i, valid[i]]))


def test_weight_grid():
    grid = hybrid.weight_grid()
    assert len(grid) == 66 == len(set(grid))
    assert all(min(w) >= 0 and sum(w) == 10 for w in grid)
    assert all(abs(sum(x / 10 for x in w) - 1) < 1e-12 for w in grid)
    with pytest.raises(ValueError):
        hybrid.fuse(np.ones(2), np.ones(2), np.ones(2), (0, 0, 0))


def test_tie_break_is_wine_id_ascending():
    ids = np.array([300, 100, 200])
    assert ids[hybrid.rank_order(np.array([0.5, 0.5, 0.5]), ids)].tolist() == [100, 200, 300]
    # matrix path: columns are sorted by WineID, stable sort keeps the rule
    order, n = hybrid.order_matrix(np.array([[0.5, 0.9, 0.5, 0.5]]), np.array([[True, True, False, True]]))
    assert order[0, :n[0]].tolist() == [1, 0, 3]


def test_evaluator_rank_and_metrics():
    S = np.array([[0.9, 0.5, 0.5, 0.1], [0.2, 0.2, 0.2, 0.2]])
    valid = np.ones_like(S, dtype=bool)
    rows = np.array([True, True])
    assert evaluate.ranks_from_scores(S, valid, np.array([2, 0]), rows).tolist() == [3, 1]
    assert evaluate.ranks_from_scores(S, valid, np.array([1, 3]), rows).tolist() == [2, 4]
    m = evaluate.per_question([1, 2, 10, 11])
    assert m["HR@10"].tolist() == [1, 1, 1, 0]
    assert m["NDCG@10"] == pytest.approx([1, 1 / np.log2(3), 1 / np.log2(11), 0])
    assert m["MRR"] == pytest.approx([1, 0.5, 0.1, 1 / 11])
    assert evaluate.ranks_from_rankings({"q": [7, 8, 9]}, {"q": 9}) == {"q": 3}


def test_paired_bootstrap_is_deterministic():
    rng = np.random.default_rng(0)
    x, y = rng.random(200), rng.random(200)
    a, b = evaluate.paired_bootstrap(x, y, 500, 0), evaluate.paired_bootstrap(x, y, 500, 0)
    assert a == b and a["ci95_low"] <= a["diff"] <= a["ci95_high"]
    assert a["diff"] == pytest.approx(float((x - y).mean()))

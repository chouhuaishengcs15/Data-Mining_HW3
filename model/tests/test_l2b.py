"""L2-B: gate, adaptive fusion, predefined selection rule, frozen config."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import adaptive
import hybrid
import p3data

P3 = Path(__file__).resolve().parents[1]
L2B = p3data.ROOT / "results" / "P3_L2B"


def test_gate_is_between_0_and_1_and_monotone():
    likes = np.array([0, 1, 2, 10, 79, 81, 812], float)
    for tau in adaptive.TAUS:
        g = adaptive.gate(likes, tau)
        assert g[0] == 0 and (g >= 0).all() and (g < 1).all() and np.isfinite(g).all()
        assert (np.diff(g) > 0).all()                                   # increasing in HistoryLikes
    assert adaptive.gate(10, 10) == 0.5 and adaptive.gate(30, 10) == 0.75
    gs = np.array([adaptive.gate(likes, t) for t in adaptive.TAUS])
    assert (np.diff(gs[:, 1:], axis=0) < 0).all()                       # decreasing in tau for likes > 0


def test_gate_limits_and_invalid_inputs():
    likes = np.array([0, 1, 50, 800], float)
    assert np.allclose(adaptive.gate(likes, 1e-12), [0, 1, 1, 1])       # tau -> 0: pure CF wherever there is any like
    assert np.allclose(adaptive.gate(likes, 1e12), 0, atol=1e-9)        # tau -> inf: pure knowledge score
    for bad in (0, -1):
        with pytest.raises(ValueError):
            adaptive.gate(likes, bad)
    with pytest.raises(ValueError):
        adaptive.gate([-1.0], 10)


def test_fusion_limits_and_convexity():
    rng = np.random.default_rng(0)
    fn, cn, likes = rng.random((4, 7)), rng.random((4, 7)), rng.integers(0, 300, 7).astype(float)
    assert np.allclose(adaptive.adaptive_fuse(fn, cn, adaptive.gate(likes, 1e12)), cn, atol=1e-8)
    pos = likes > 0
    assert np.allclose(adaptive.adaptive_fuse(fn, cn, adaptive.gate(likes, 1e-12))[:, pos], fn[:, pos])
    s = adaptive.adaptive_fuse(fn, cn, adaptive.gate(likes, 30))
    assert (s >= np.minimum(fn, cn) - 1e-12).all() and (s <= np.maximum(fn, cn) + 1e-12).all()
    assert np.allclose(adaptive.fixed_fuse(fn, cn, 10), fn, atol=1e-15) and np.allclose(adaptive.fixed_fuse(fn, cn, 0), cn, atol=1e-15)
    assert np.allclose(adaptive.fixed_fuse(fn, cn, 6), 0.6 * fn + 0.4 * cn)
    with pytest.raises(ValueError):
        adaptive.fixed_fuse(fn, cn, 11)


def test_hand_computed_example():
    # three candidates: popular / mid / unseen wine, tau = 10
    f, c, likes = np.array([0.9, 0.5, 0.1]), np.array([0.2, 0.6, 1.0]), np.array([90.0, 10.0, 0.0])
    ranked, s = adaptive.recommend(f, c, likes, 10, np.array([11, 22, 33]))
    fn, cn = np.array([1.0, 0.5, 0.0]), np.array([0.0, 0.5, 1.0])
    exp = np.array([0.9 * 1.0 + 0.1 * 0.0, 0.5 * 0.5 + 0.5 * 0.5, 0.0 * 0.0 + 1.0 * 1.0])
    assert np.allclose(np.sort(s)[::-1], np.sort(exp)[::-1]) and ranked.tolist() == [33, 11, 22]
    assert np.allclose(hybrid.minmax(f), fn) and np.allclose(hybrid.minmax(c), cn)


def test_gate_uses_only_history_likes_of_the_candidate(bundle):
    h = p3data.load_history()
    likes = h[h["Liked"] == 1].groupby("WineID").size().reindex(bundle.items).fillna(0).to_numpy()
    assert np.array_equal(likes, bundle.likes)                          # likes before 2020, nothing else
    by_wine = pd.read_csv(L2B / "gate_by_wine.csv")
    assert np.array_equal(by_wine["WineID"], bundle.items) and np.array_equal(by_wine["HistoryLikes"], likes)
    for tau in adaptive.TAUS:
        assert np.allclose(by_wine[f"g_tau{tau}"], adaptive.gate(likes, tau), atol=1e-6)
    src = (P3 / "adaptive.py").read_text(encoding="utf-8")
    names = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)} | \
            {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not {"evaluate", "load_answers", "load_questions", "is_tail"} & names


@pytest.fixture(scope="module")
def ctx2():
    import run_l2b
    return run_l2b.prepare()


def test_raw_and_processed_share_gate_backbone_and_setting(ctx2, bundle):
    import run_l2b
    cfg, digest = run_l2b.load_frozen_config()
    models = run_l2b.build_models(ctx2, cfg)
    n = ctx2["norm"]
    for fam, (cf, kn) in run_l2b.FAMILIES.items():
        r, p = models[f"{fam}_Raw"], models[f"{fam}_Processed"]
        assert r["tau"] == p["tau"] == cfg["families"][fam]["strict_common"]["value"] and r["setting"] == p["setting"]
        g = adaptive.gate(bundle.likes, r["tau"])[None, :]
        for v, m in (("raw", r), ("processed", p)):       # same gate, same collaborative branch; only the knowledge branch differs
            assert np.array_equal(m["S"], adaptive.adaptive_fuse(n[cf], n[f"{'C' if kn == 'C' else 'K'}_{v}"], g))
            assert np.isfinite(m["S"]).all()
    assert models["Fix_ItemCF_Content_Raw"]["setting"] == models["Fix_ItemCF_Content_Processed"]["setting"]


def test_adaptive_rankings_are_complete_permutations_and_match_single_question_path(ctx2, bundle):
    import collaborative
    import content
    import run_l2b
    cfg, _ = run_l2b.load_frozen_config()
    m = run_l2b.build_models(ctx2, cfg)["Ada_ItemCF_Content_Processed"]
    order, nv = hybrid.order_matrix(m["S"], bundle.valid)
    for i in range(0, bundle.n, 41):
        ranked = bundle.items[order[i, :nv[i]]]
        assert len(set(ranked.tolist())) == len(ranked) and np.array_equal(np.sort(ranked), bundle.candidates(i))
        v = bundle.valid[i]
        c, h = bundle.item_rows[v], bundle.hist_rows[i]
        single, s = adaptive.recommend(collaborative.cf_scores(ctx2["S"], h, c),
                                       content.content_scores(ctx2["feats"]["processed"], h, c), bundle.likes[v], m["tau"], bundle.items[v])
        assert np.array_equal(single, ranked) and np.isfinite(s).all()


def test_selection_rule_on_synthetic_tables():
    import run_l2b
    ref = {"NDCG@10": 0.100, "NDCG@10_tail": 0.010}
    row = lambda kind, value, o, t: {"kind": kind, "parameter": "tau" if kind == "adaptive" else "cf_weight",  # noqa: E731
                                     "value": value, "NDCG@10": o, "NDCG@10_tail": t}
    df = pd.DataFrame([row("adaptive", 1, 0.100, 0.011), row("adaptive", 10, 0.096, 0.016), row("adaptive", 30, 0.094, 0.030)])
    best, d = run_l2b.select(df, ref)
    assert best["value"] == 10 and best["A_meets_tail_target"] and d["feasible"].tolist() == [True, True, False]
    # nothing inside the tolerance -> nothing is selected (the threshold is not relaxed)
    best, _ = run_l2b.select(pd.DataFrame([row("adaptive", 30, 0.090, 0.030)]), ref)
    assert best is None
    # the pure-CF and pure-content endpoints of the fixed model are degenerate and cannot be selected
    df = pd.DataFrame([row("fixed", 1.0, 0.100, 0.050), row("fixed", 0.0, 0.099, 0.060), row("fixed", 0.8, 0.099, 0.012),
                       row("fixed", 0.7, 0.099, 0.012)])
    best, _ = run_l2b.select(df, ref)
    assert best["value"] == 0.8                                         # tie on tail and overall -> larger CF weight


def test_config_frozen_selected_on_a_only_and_criteria_unchanged():
    import run_l2b
    cfg, digest = run_l2b.load_frozen_config()
    assert len(digest) == 64 and cfg["inputs"] == run_l2b.l2.input_hashes()
    assert cfg["criteria"] == run_l2b.CRITERIA and cfg["criteria"]["delta_overall_ndcg"] == 0.005 \
        and cfg["criteria"]["epsilon_tail_ndcg"] == 0.005
    tun = pd.read_csv(L2B / "tuning_validation_A.csv")
    assert set(tun["split"]) == {"A"}
    ref = cfg["reference_on_A"]
    for fam, f in cfg["families"].items():
        best, _ = run_l2b.select(tun[(tun.family == fam) & (tun.variant == "raw")].drop(
            columns=["degenerate", "feasible", "tail_gain", "meets_tail_target"]), ref)
        assert (best and best["value"]) == (f["strict_common"] and f["strict_common"]["value"])


def test_earlier_gates_untouched_and_no_test_answers():
    man = json.loads((L2B / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert man["answers_of_test_split_read"] is False and man["test_evaluation_run"] is False
    assert man["reference_regression_max_abs_diff_vs_gate2"] < 1e-6
    for folder in ("P3", "P3_L2"):
        prev = json.loads((p3data.ROOT / "results" / folder / "experiment_manifest.json").read_text(encoding="utf-8"))
        for name, digest in prev["deterministic_outputs_sha256"].items():
            assert p3data.sha256_bytes(p3data.ROOT / "results" / folder / name) == digest, f"{folder}/{name}"
    code = (f"import sys; sys.dont_write_bytecode=True; sys.path.insert(0, r'{P3}'); import run_l2b\n"
            f"try:\n    open(r'{p3data.DATASET / 'test_questions.jsonl'}'.replace('questions', 'answers'))\n    print('OPENED')\n"
            "except PermissionError:\n    print('BLOCKED')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=p3data.ROOT)
    assert out.stdout.strip().endswith("BLOCKED"), out.stdout + out.stderr


def test_rerun_gives_identical_scores(ctx2, bundle):
    import run_l2b
    cfg, _ = run_l2b.load_frozen_config()
    a = run_l2b.build_models(ctx2, cfg)
    b = run_l2b.build_models(run_l2b.prepare(), cfg)
    for name in a:
        assert np.array_equal(a[name]["S"], b[name]["S"]), name
    saved = json.loads((L2B / "experiment_manifest.json").read_text(encoding="utf-8"))["deterministic_outputs_sha256"]
    for name, digest in saved.items():
        assert p3data.sha256_bytes(L2B / name) == digest, name

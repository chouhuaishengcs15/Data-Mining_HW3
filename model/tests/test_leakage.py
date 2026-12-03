"""No test answers, no raw post-2019 ratings, answers only inside the evaluator."""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

import guard
import p3data

P3 = Path(__file__).resolve().parents[1]
SCORING = ["p3data.py", "content.py", "collaborative.py", "hybrid.py", "predict.py"]
ALL = sorted(p.name for p in P3.glob("*.py"))


def test_guard_blocks_test_answers_and_raw_ratings():
    for target in (p3data.DATASET / "test_answers.jsonl",
                   p3data.ROOT / "data" / "source" / "XWines_Slim_150K_ratings.csv"):
        with pytest.raises(PermissionError):
            open(target, encoding="utf-8")
    assert not guard.is_blocked(p3data.DATASET / "val_answers.jsonl")


def test_p1_loader_cannot_reach_test_answers():
    from load_data import load_answers
    with pytest.raises(PermissionError):
        load_answers("test")
    import pandas as pd
    with pytest.raises(PermissionError):
        pd.read_json(p3data.DATASET / "test_answers.jsonl", lines=True)


def test_bundle_and_evaluator_refuse_the_test_split(bundle):
    import copy
    import evaluate
    with pytest.raises(PermissionError):
        p3data.load_bundle("test")
    fake = copy.copy(bundle)
    fake.split = "test"
    with pytest.raises(PermissionError):
        evaluate.load_val_answer_cols(fake)


@pytest.mark.parametrize("entry", ["run_validation.py", "reproduce_p2.py", "predict.py", "check_data_p3.py"])
def test_entry_points_install_the_guard(entry):
    """Importing an entry point must leave test answers unopenable in that process."""
    code = (f"import sys, runpy; sys.dont_write_bytecode=True; sys.path.insert(0, r'{P3}');"
            f"import importlib; importlib.import_module('{entry[:-3]}');"
            f"\ntry:\n    open(r'{p3data.DATASET / 'test_answers.jsonl'}')\n    print('OPENED')\n"
            "except PermissionError:\n    print('BLOCKED')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=p3data.ROOT)
    assert out.stdout.strip().endswith("BLOCKED"), out.stdout + out.stderr


@pytest.mark.parametrize("name", SCORING)
def test_scoring_modules_never_touch_answers(name):
    src = (P3 / name).read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
            {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
            {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert "load_answers" not in names and "evaluate" not in names
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
               and not n.value.lstrip().startswith(('"""', "Recommendation pipeline", "P3 view"))]
    assert not any("_answers" in s and len(s) < 80 for s in strings)


@pytest.mark.parametrize("name", [n for n in ALL if n != "guard.py"])
def test_no_module_names_the_test_answers_or_raw_ratings(name):
    tree = ast.parse((P3 / name).read_text(encoding="utf-8"))
    doc = ast.get_docstring(tree) or ""
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.strip() != doc.strip():
            assert "test_answers" not in n.value and "150K_ratings" not in n.value
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) in ("load_answers", "_p1_load_answers"):
            assert [a.value for a in n.args if isinstance(a, ast.Constant)] == ["val"]


def test_stage_a_hides_validation_b_answers(bundle):
    import evaluate
    cols = evaluate.load_val_answer_cols(bundle, half="A")
    assert (cols[bundle.half == "B"] == -1).all() and (cols[bundle.half == "A"] >= 0).all()
    import numpy as np
    S = np.zeros(bundle.valid.shape)
    with pytest.raises(ValueError):
        evaluate.ranks_from_scores(S, bundle.valid, cols, bundle.half == "B")

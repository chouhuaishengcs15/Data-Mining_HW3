"""Repository layout after moving model/p3/ to model/: paths, documents, notebooks, command-line entry points."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import p3data

MODEL = Path(__file__).resolve().parents[1]
ROOT = MODEL.parent
DOCS = sorted(MODEL.glob("*.md"))
NOTEBOOKS = sorted(MODEL.glob("*.ipynb"))


def test_layout_and_root():
    assert MODEL.name == "model" and not (MODEL / "p3").exists()
    assert p3data.ROOT == ROOT and p3data.HERE == MODEL
    assert (ROOT / "data" / "dataset" / "history.csv").exists() and p3data.DATASET == ROOT / "data" / "dataset"
    for name in ("recommend.py", "export_rankings.py", "evaluate.py", "P3_HANDOFF.md", "P3_Final.ipynb", "README.md",
                 "requirements.txt", "requirements-optional.txt", "README_L1.md"):
        assert (MODEL / name).exists(), name
    assert len(NOTEBOOKS) == 5 and len(list(MODEL.glob("*.py"))) >= 25


def test_no_code_or_notebook_source_uses_the_old_path():
    for p in [*MODEL.glob("*.py"), *MODEL.glob("tests/*.py")]:
        if p.name == "test_layout.py":
            continue
        assert "model/p3" not in p.read_text(encoding="utf-8"), p.name
    for nb in NOTEBOOKS:
        for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]:
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            assert "model/p3" not in src and '"p3"' not in src, nb.name


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_documents_mention_the_old_path_only_as_history_and_links_resolve(doc):
    text = doc.read_text(encoding="utf-8")
    for line in text.splitlines():
        if "model/p3" in line:
            assert "歷史" in line or "historical" in line.lower() or "讀成" in line, f"{doc.name}: {line[:80]}"
    for target in re.findall(r"\]\(([^)#]+?)(?:#[^)]*)?\)", text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        assert (doc.parent / target).exists(), f"{doc.name}: broken link {target}"
    for cmd in re.findall(r"python (model/[\w./-]+\.py)", text):
        assert (ROOT / cmd).exists(), f"{doc.name}: command points to a missing file {cmd}"


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_notebooks_are_executed_without_errors(nb):
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert code and all(c.get("execution_count") for c in code), "notebook is not fully executed"
    for c in code:
        for o in c.get("outputs", []):
            assert o.get("output_type") != "error", f"{nb.name}: {o.get('ename')}"
            text = "".join(o.get("text", [])) if o.get("output_type") == "stream" else ""
            assert "Traceback" not in text and "model/p3" not in text


def _run(*args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


def test_command_line_entry_points(tmp_path):
    out = _run("model/recommend.py", "--list")
    assert out.returncode == 0 and "ItemCF" in out.stdout and "FE_EASE_Raw" in out.stdout
    out = _run("model/recommend.py", "--model", "ItemCF", "--question", "val_00050", "--top", "4")
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    assert "905 candidates" in lines[1] and lines[2].split()[:2] == ["1", "112834"] and lines[5].split()[:2] == ["4", "111448"]
    assert "0.095195" in lines[5]
    for script in ("run_validation.py", "run_l2.py", "run_l2b.py", "run_l2c.py", "run_l2d.py", "finalize.py", "export_rankings.py",
                   "evaluate.py", "lightfm_train.py"):
        h = _run(f"model/{script}", "--help")
        assert h.returncode == 0 and "usage" in h.stdout.lower(), script


def test_export_then_evaluate_from_the_repo_root(tmp_path):
    out = _run("model/export_rankings.py", "--model", "MostPop", "--split", "val", "--out", str(tmp_path))
    assert out.returncode == 0, out.stderr
    ev = _run("model/evaluate.py", "--rankings", str(tmp_path / "rankings_val_MostPop.jsonl.gz"))
    assert ev.returncode == 0, ev.stderr
    m = json.loads(ev.stdout)
    assert m["validation_B"]["n"] == 2267 and m["validation_B"]["HR@10"] == pytest.approx(0.119541, abs=1e-6)
    assert m["validation_B"]["NDCG@10"] == pytest.approx(0.0555, abs=1e-4) and m["validation_B"]["tail_hits"] == 0
    bad = tmp_path / "bad.jsonl.gz"
    import gzip
    with gzip.open(tmp_path / "rankings_val_MostPop.jsonl.gz", "rt") as f, gzip.open(bad, "wt") as g:
        for i, line in enumerate(f):
            r = json.loads(line)
            if i == 3:
                r["ranked_wine_ids"] = r["ranked_wine_ids"][:-1]          # one candidate missing
            g.write(json.dumps(r) + "\n")
    assert _run("model/evaluate.py", "--rankings", str(bad)).returncode != 0

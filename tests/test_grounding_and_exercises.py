"""Tests for AST scouting, source citation verification, and exercise mutation testing."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import nbformat as nb

from scripts.audit_notebook import audit_book
from scripts.check_sources import check_sources
from scripts.claims import exercise
from scripts.lesson import build
from scripts.notebook_checks import check_pair, locale_cell, mutate_assignments, verify_exercises
from scripts.scout import scout
from scripts.verify_notebooks import verify


SAMPLE_MODULE = """class Scaler:
    def fit(self, X, y=None):
        return self.partial_fit(X, y)

    def partial_fit(self, X, y=None, copy=True):
        scale = 1.0
        return scale


def helper(x, threshold=0.5, *, exact=False):
    return x > threshold
"""

SAMPLE_TEST = """def test_helper_default():
    assert helper(1.0) is True
"""


class ScoutAndSourcesTests(unittest.TestCase):
    def test_scout_extracts_defaults_lines_and_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "tests").mkdir()
            (root / "pkg" / "core.py").write_text(SAMPLE_MODULE, encoding="utf-8")
            (root / "tests" / "test_core.py").write_text(SAMPLE_TEST, encoding="utf-8")
            (root / "LICENSE").write_text("MIT", encoding="utf-8")

            report = scout(root, ["Scaler.partial_fit", "helper"])
            self.assertEqual(report["licenses"], ["LICENSE"])
            pf = report["results"][0]["definitions"][0]
            self.assertEqual(pf["qualname"], "Scaler.partial_fit")
            self.assertEqual(pf["signature"], "(self, X, y=None, copy=True)")
            self.assertEqual((pf["start"], pf["end"]), (5, 7))

            hp = report["results"][1]["definitions"][0]
            self.assertEqual(hp["signature"], "(x, threshold=0.5, *, exact=False)")
            self.assertTrue(any("test_helper_default" in t for t in report["results"][1]["tests"]))

    def test_source_checker_catches_wrong_enclosing_symbol_and_bad_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "core.py").write_text(SAMPLE_MODULE, encoding="utf-8")

            good = nb.v4.new_notebook(
                cells=[
                    nb.v4.new_markdown_cell(
                        "See `partial_fit` (`core.py:6`), `pkg/core.py:10-11`, and `core.py:helper`."
                    )
                ]
            )
            problems, verified = check_sources(good, root)
            self.assertEqual(problems, [])
            self.assertEqual(len(verified), 3)

            # Wrong symbol paired with line 6 (which belongs to partial_fit, not fit)
            wrong_sym = nb.v4.new_notebook(
                cells=[nb.v4.new_markdown_cell("Claims `fit` (`core.py:6`) sets scale.")]
            )
            problems, _ = check_sources(wrong_sym, root)
            self.assertEqual(len(problems), 1)
            self.assertIn("partial_fit", problems[0])

            # Missing file, out-of-bounds line, missing symbol
            bad_refs = nb.v4.new_notebook(
                cells=[
                    nb.v4.new_markdown_cell(
                        "Bad refs: `missing.py:1`, `core.py:999`, `core.py:nonexistent`."
                    )
                ]
            )
            problems, _ = check_sources(bad_refs, root)
            self.assertEqual(len(problems), 3)


class ExerciseMutationTests(unittest.TestCase):
    def test_mutate_assignments_preserves_code_and_catches_missing(self):
        src = "rate = 0.1  # edit me\nval = rate * 10\nassert val > 0"
        mutated = mutate_assignments(src, {"rate": 0.5})
        self.assertIn("rate = 0.5  # edit me", mutated)
        self.assertIn("assert val > 0", mutated)
        with self.assertRaisesRegex(ValueError, "not assigned at top level"):
            mutate_assignments(src, {"unknown_param": 1})

    def test_verify_exercises_passes_invariant_and_catches_hardcoded_assertion(self):
        # 1. Good exercise: invariant holds for both default and mutated inputs
        good = build(
            [
                nb.v4.new_markdown_cell("# Demo"),
                nb.v4.new_code_cell("base = [1, 2, 3]"),
                exercise(
                    "scale = 2\nout = [v * scale for v in base]\n"
                    "assert len(out) == len(base) and out[0] == base[0] * scale\n"
                    "if scale == 2:\n    assert out == [2, 4, 6]\nprint(out)",
                    try_values=[{"scale": 3}, {"scale": 0}],
                ),
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            verify({"good.ipynb": nb.writes(good).encode()}, require_exercises=True)

        # 2. Broken exercise: hardcoded default assertion crashes when reader changes scale
        broken = build(
            [
                nb.v4.new_markdown_cell("# Broken"),
                nb.v4.new_code_cell("base = [1, 2, 3]"),
                exercise(
                    "scale = 2\nout = [v * scale for v in base]\n"
                    "assert out == [2, 4, 6]  # breaks if scale != 2!\nprint(out)",
                    try_values=[{"scale": 3}],
                ),
            ]
        )
        with self.assertRaisesRegex(ValueError, "exercise mutation #1"):
            verify_exercises(broken)

    def test_bilingual_pair_checks_exercise_mutations_match(self):
        zh = nb.v4.new_notebook(
            cells=[
                locale_cell("zh"),
                exercise("k = 2\nassert k > 0", try_values=[{"k": 3}]),
            ]
        )
        en = nb.v4.new_notebook(
            cells=[
                locale_cell("en"),
                exercise("k = 2\nassert k > 0", try_values=[{"k": 5}]),
            ]
        )
        with self.assertRaisesRegex(ValueError, "exercise mutations differ"):
            check_pair(zh, en)

    def test_audit_reports_third_party_imports(self):
        doc = nb.v4.new_notebook(
            cells=[
                nb.v4.new_code_cell(
                    'import sys\nif "google.colab" in sys.modules:\n    import colab_only_pkg\nimport json\nimport numpy as np',
                    execution_count=1,
                )
            ]
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(audit_book(doc, "imports.ipynb"))
        out = buf.getvalue()
        self.assertIn("imports: numpy", out)
        self.assertNotIn("colab_only_pkg", out)
        self.assertNotIn("json", out)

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
    def __init__(self, *, with_mean=True, with_std=True):
        self.with_mean = with_mean
        self.with_std = with_std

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

            report = scout(root, ["Scaler", "Scaler.partial_fit", "helper"])
            self.assertEqual(report["licenses"], ["LICENSE"])
            # Querying a bare class must also surface its __init__ defaults
            cls_defs = [d["qualname"] for d in report["results"][0]["definitions"]]
            self.assertIn("Scaler", cls_defs)
            self.assertIn("Scaler.__init__", cls_defs)
            ctor = next(d for d in report["results"][0]["definitions"] if d["qualname"] == "Scaler.__init__")
            self.assertEqual(ctor["signature"], "(self, *, with_mean=True, with_std=True)")

            pf = report["results"][1]["definitions"][0]
            self.assertEqual(pf["qualname"], "Scaler.partial_fit")
            self.assertEqual(pf["signature"], "(self, X, y=None, copy=True)")
            self.assertEqual((pf["start"], pf["end"]), (9, 11))

            hp = report["results"][2]["definitions"][0]
            self.assertEqual(hp["signature"], "(x, threshold=0.5, *, exact=False)")
            self.assertTrue(any("test_helper_default" in t for t in report["results"][2]["tests"]))

    def test_source_checker_catches_wrong_class_spilling_range_and_zero_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "core.py").write_text(SAMPLE_MODULE, encoding="utf-8")

            good = nb.v4.new_notebook(
                cells=[
                    nb.v4.new_markdown_cell(
                        "See `Scaler.partial_fit` (`core.py:10`), `pkg/core.py:14-15`, and `core.py:helper`."
                    )
                ]
            )
            problems, verified = check_sources(good, root)
            self.assertEqual(problems, [])
            self.assertEqual(len(verified), 3)

            # Wrong symbol, wrong class prefix, fabricated class, and spilling line range must all FAIL
            for text in [
                "Claims `fit` (`core.py:10`) sets scale.",
                "Wrong class `OtherScaler.partial_fit` (`core.py:10`).",
                "Fabricated class `NoSuchClass.partial_fit` (`core.py:10`).",
                "Fabricated symbol ref `core.py:NoSuchClass.partial_fit`.",
                "Spilling range `fit` (`core.py:6-11`).",
            ]:
                with self.subTest(text=text):
                    bad = nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(text)])
                    problems, _ = check_sources(bad, root)
                    self.assertEqual(len(problems), 1)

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

            # Zero citations must NOT print PASS and must fail when require_sources=True
            no_cites = build([nb.v4.new_markdown_cell("# Plain"), nb.v4.new_code_cell("print(1)")])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                verify({"plain.ipynb": nb.writes(no_cites).encode()}, source_root=root)
            self.assertIn("NOT CHECKED", buf.getvalue())
            self.assertNotIn("0 source citation(s) PASS", buf.getvalue())
            with self.assertRaisesRegex(ValueError, "0 explicit .py citations"):
                with contextlib.redirect_stdout(io.StringIO()):
                    verify(
                        {"plain.ipynb": nb.writes(no_cites).encode()},
                        source_root=root,
                        require_sources=True,
                    )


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

        # 3. Broken downstream cell: exercise itself passes, but a later cell hardcodes default output
        downstream_broken = build(
            [
                nb.v4.new_markdown_cell("# Downstream break"),
                exercise("x = 2\ny = 2 * x\nassert y == 2 * x", try_values=[{"x": 3}]),
                nb.v4.new_code_cell("assert y == 4  # breaks when x becomes 3"),
            ]
        )
        with self.assertRaisesRegex(ValueError, "exercise mutation #1"):
            verify_exercises(downstream_broken)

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

    def test_audit_reports_and_checks_declared_third_party_imports(self):
        doc = nb.v4.new_notebook(
            cells=[
                nb.v4.new_code_cell(
                    'import sys\nif "google.colab" in sys.modules:\n    import colab_only_pkg\nimport json\nimport numpy as np\nimport sklearn',
                    execution_count=1,
                )
            ]
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(audit_book(doc, "imports.ipynb"))
        out = buf.getvalue()
        self.assertIn("imports: numpy, sklearn", out)
        self.assertNotIn("colab_only_pkg", out)
        self.assertNotIn("json", out)

        # Matching declared required deps (with PyPI dist name mapping) PASSES
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(audit_book(doc, "ok.ipynb", declared_deps=["numpy", "scikit-learn==1.6.1"]))

        # Declaring sklearn as optional while importing it unconditionally MUST FAIL
        doc.metadata["r2n_deps"] = {"required": ["numpy"], "optional": ["scikit-learn"]}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(audit_book(doc, "contradiction.ipynb"))
        self.assertIn("declared optional but imported unconditionally", buf.getvalue())

        # Missing required dep MUST FAIL
        doc.metadata["r2n_deps"] = {"required": ["numpy"], "optional": []}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(audit_book(doc, "missing_dep.ipynb"))
        self.assertIn("missing from declared required dependencies", buf.getvalue())

    def test_audit_rejects_unexpected_stderr_but_allows_font_notice(self):
        from scripts.audit_notebook import FONT_NOTICE

        clean = nb.v4.new_notebook(
            cells=[
                nb.v4.new_code_cell(
                    "print('ok')",
                    execution_count=1,
                    outputs=[nb.v4.new_output("stream", name="stderr", text=FONT_NOTICE + "\n")],
                )
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(audit_book(clean, "font_notice_ok.ipynb"))

        noisy = nb.v4.new_notebook(
            cells=[
                nb.v4.new_code_cell(
                    "float([1.0])",
                    execution_count=1,
                    outputs=[
                        nb.v4.new_output(
                            "stream",
                            name="stderr",
                            text="/tmp/ipykernel_123/cell.py:1: DeprecationWarning: scalar conversion\n",
                        )
                    ],
                )
            ]
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(audit_book(noisy, "depwarn.ipynb"))
        self.assertIn("unexpected stderr output", buf.getvalue())

    def test_audit_font_placement_and_cjk_disclosure(self):
        # 1. Top-level font assertion before plotting must FAIL
        preplot = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell("# 讲义\n依赖：需安装中文字体。"),
                nb.v4.new_code_cell('assert fonts, "未找到中文字体"', execution_count=1),
                nb.v4.new_code_cell("def stage1(x): return x", execution_count=2),
            ]
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(audit_book(preplot, "preplot.ipynb"))
        self.assertIn("top-level font/glyph assertion before plotting", buf.getvalue())

        # 2. CJK notebook with glyph gate inside plotting helper but NO font disclosure must FAIL
        undisclosed = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell("# 中文讲义\n依赖：numpy、matplotlib。"),
                nb.v4.new_code_cell(
                    'def check_fig(fig):\n    assert not bad, "Glyph missing"\n'
                    'label = "中文标题"',
                    execution_count=1,
                ),
            ]
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(audit_book(undisclosed, "undisclosed.ipynb"))
        self.assertIn("undeclared system CJK font dependency", buf.getvalue())

        # 3. Documenting the CJK font prerequisite in Markdown makes it PASS
        undisclosed.cells[0].source += "\n绘图需系统已安装中文字体（Linux 可用 `fonts-noto-cjk`）。"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(audit_book(undisclosed, "disclosed.ipynb"))

        # 4. English locale notebook using shared glyph helper does NOT need a CJK font note
        en_book = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell("# English lesson\nDeps: numpy, matplotlib."),
                nb.v4.new_code_cell("LANG = 'en'", execution_count=1, metadata={"r2n": {"role": "locale"}}),
                nb.v4.new_code_cell(
                    'def check_fig(fig):\n    assert not bad, "Glyph missing"',
                    execution_count=2,
                ),
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(audit_book(en_book, "en_ok.ipynb"))

    def test_audit_catches_prose_optional_dependency_contradiction(self):
        # Chinese contradiction (matches v1.4.0 classify-06)
        zh_bad = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell("若不安装 matplotlib，可跳过绘图单元，其余单元照常运行。"),
                nb.v4.new_code_cell("import matplotlib.pyplot as plt", execution_count=1),
            ]
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(audit_book(zh_bad, "zh_contra.ipynb"))
        self.assertIn("dependency contradiction", buf.getvalue())

        # English contradiction
        en_bad = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell("Matplotlib is optional; without matplotlib you can skip plotting."),
                nb.v4.new_code_cell("import matplotlib.pyplot as plt", execution_count=1),
            ]
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(audit_book(en_bad, "en_contra.ipynb"))
        self.assertIn("dependency contradiction", buf.getvalue())

        # Non-contradictory prose (Colab optional setup / explicit required note) PASSES
        ok_doc = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell(
                    "Optional Colab setup installs matplotlib. Locally, matplotlib is required, not optional."
                ),
                nb.v4.new_code_cell("import matplotlib.pyplot as plt", execution_count=1),
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(audit_book(ok_doc, "ok_prose.ipynb"))

    def test_plot_style_strict_and_headless_optout(self):
        import os
        import warnings
        from assets.plot_style import assert_no_glyph_warnings

        class _FakeCanvas:
            def draw(self):
                warnings.warn("Glyph 20013 missing from font(s) DejaVu Sans.")

        class _FakeFig:
            canvas = _FakeCanvas()

        with self.assertRaisesRegex(AssertionError, "Missing glyph"):
            assert_no_glyph_warnings(_FakeFig(), strict=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert_no_glyph_warnings(_FakeFig(), strict=False)
        self.assertTrue(any("Missing glyph" in str(w.message) for w in caught))

        prev = os.environ.get("R2N_ALLOW_MISSING_CJK")
        os.environ["R2N_ALLOW_MISSING_CJK"] = "1"
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert_no_glyph_warnings(_FakeFig())
            self.assertTrue(any("Missing glyph" in str(w.message) for w in caught))
        finally:
            if prev is None:
                os.environ.pop("R2N_ALLOW_MISSING_CJK", None)
            else:
                os.environ["R2N_ALLOW_MISSING_CJK"] = prev

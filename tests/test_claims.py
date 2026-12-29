"""End-to-end and negative controls for computed summaries and tables."""

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

import nbformat as nb

from scripts.claims import check_claims, claim, evidence, render_claims
from scripts.lesson import build
from scripts.notebook_checks import check_pair, locale_cell
from scripts.verify_notebooks import verify


def lesson(lang="zh"):
    heading = {
        "zh": "准确率 {hits}%，代价{cost:vs:best} {best}，默认保留 {n} 行。",
        "en": "Accuracy {hits}%, cost {cost:vs:best} {best}, kept {n} rows.",
    }
    return build(
        [
            claim(heading[lang], lang=lang),
            locale_cell(lang),
            nb.v4.new_code_cell("counts = [40, 41]"),
            evidence("dict(hits=sum(counts), cost=31/6, best=5, n=len(range(5)))"),
            claim("| {hits} | {cost:.3f} | {n} |", lang=lang),
        ]
    )


class ClaimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.zh, cls.en = lesson("zh"), lesson("en")

    def test_valid(self):
        self.assertIn("高于 5", self.zh.cells[0].source)
        self.assertIn("greater than 5", self.en.cells[0].source)
        check_pair(self.zh, self.en)
        self.assertEqual(len(check_claims(self.zh)), 2)
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp) / "new.zip"
            verify(
                {
                    "a.zh.ipynb": nb.writes(self.zh).encode(),
                    "a.en.ipynb": nb.writes(self.en).encode(),
                },
                bundle=out,
            )
            self.assertTrue(out.is_file())

    def test_wrong_markdown_is_never_repaired_by_verification(self):
        for i, old, new in [
            (0, "81%", "91%"),
            (0, "高于", "低于"),
            (0, "5 行", "6 行"),
            (4, "5.167", "5.168"),
        ]:
            with self.subTest(old=old):
                bad = copy.deepcopy(self.zh)
                bad.cells[i].source = bad.cells[i].source.replace(old, new)
                with self.assertRaisesRegex(ValueError, "bound Markdown differs"):
                    check_claims(bad)
                self.assertIn(new, bad.cells[i].source)

    def test_unbound_opt_in_cannot_skip_marked_cells(self):
        bad = copy.deepcopy(self.zh)
        bad.cells[0].source = "wrong"
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp) / "bad.zip"
            with self.assertRaisesRegex(ValueError, "bound Markdown differs"):
                verify(
                    {"bad.ipynb": nb.writes(bad).encode()},
                    bundle=out,
                    allow_unbound=True,
                )
            self.assertFalse(out.exists())

    def test_unequal_fields_and_results(self):
        bad = copy.deepcopy(self.en)
        bad.cells[-1].metadata.r2n.template = "{hits} {best:.3f} {n}"
        render_claims(bad)
        with self.assertRaisesRegex(ValueError, "different fields"):
            check_pair(self.zh, bad)
        bad = copy.deepcopy(self.en)
        bad.cells[3].outputs[0].data["application/json"]["hits"] = 95
        render_claims(bad)
        with self.assertRaisesRegex(ValueError, "results differ"):
            check_pair(self.zh, bad)

    def test_removal_invalid_format_and_nonfinite(self):
        bad = copy.deepcopy(self.zh)
        bad.cells[-1].metadata.clear()
        with self.assertRaisesRegex(ValueError, "layout"):
            check_claims(bad)
        for spec in (
            "no substitutions",
            "{missing}",
            "{hits.__class__}",
            "{hits:9999999}",
            "{hits:vs:absent}",
            "{hits!a}",
            "{hits[{best}]}",
        ):
            with self.subTest(spec=spec):
                bad = copy.deepcopy(self.zh)
                bad.cells[0].metadata.r2n.template = spec
                with self.assertRaises(ValueError):
                    render_claims(bad)
        bad = copy.deepcopy(self.zh)
        bad.cells[3].outputs[0].data["application/json"]["cost"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            check_claims(bad)

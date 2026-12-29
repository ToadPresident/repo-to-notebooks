"""Run with python -m unittest discover -v. No external checkouts or network needed."""

import contextlib
import copy
import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import nbformat as nb

from scripts.audit_notebook import audit_book
from scripts.notebook_checks import (
    FONT_NOTICE,
    check_pair,
    compare_outputs,
    execute_clean,
    locale_cell,
    timing_pattern,
)
from scripts.verify_notebooks import snapshot, verify

GUARD = "import sys\nif 'google.colab' in sys.modules:\n    pass"


def stream(text, name="stdout"):
    return nb.v4.new_output("stream", name=name, text=text)


def book(*sources):
    return nb.v4.new_notebook(
        cells=[nb.v4.new_code_cell(src, execution_count=i) for i, src in enumerate(sources, 1)]
    )


def audit(*sources):
    with contextlib.redirect_stdout(io.StringIO()):
        return audit_book(book(*sources), "test.ipynb")


class StaticChecks(unittest.TestCase):
    def test_guard(self):
        self.assertTrue(
            audit(GUARD + "\n    import subprocess as sp\n    if True:\n        sp.run([])")
        )
        self.assertTrue(
            audit("import sys, os as o\nif 'google.colab' in sys.modules and x:\n    o.system('x')")
        )
        self.assertTrue(audit(GUARD, "print('subprocess is a name')"))

    def test_false_guards(self):
        for src in [
            "# google.colab\nimport subprocess\nsubprocess.run([])",
            "'google.colab'\nimport os as o\no.system('x')",
            GUARD + "\nelse:\n    import subprocess as sp\n    sp.run([])",
            GUARD + "\nimport subprocess as sp\nsp.run([])",
            GUARD + "\n    def later():\n        subprocess.run([])",
            GUARD + "\nfrom os import system as s\ns('x')",
            "if 'google.colab' not in sys.modules:\n    subprocess.run([])",
            "if 'google.colab' in sys.modules or other:\n    subprocess.run([])",
            "if 'google.colab' in sys.modules and os.system('x'):\n    pass",
        ]:
            with self.subTest(src=src):
                self.assertFalse(audit(src))
        self.assertFalse(audit(GUARD + "\n    from subprocess import run as r", "r([])"))
        self.assertFalse(audit(GUARD, GUARD + "\n    subprocess.run([])"))
        # Rebinding inside Colab guard and calling outside must fail
        self.assertFalse(audit(GUARD + "\n    import subprocess as sp\n    go = sp.run", "go([])"))
        self.assertFalse(audit("import subprocess as sp\nx, y = print, sp.run", "y([])"))
        self.assertFalse(audit("import os as o\nfn: object = o.system", "fn('x')"))
        self.assertFalse(audit("import subprocess as sp\nif flag:\n    go = sp.call\nelse:\n    go = print", "go([])"))
        # Valid sys/modules alias inside first code cell
        self.assertTrue(
            audit("import sys as s, subprocess as p\nif 'google.colab' in s.modules:\n    p.run([])")
        )

    def test_unexecuted_and_warning(self):
        doc = book(GUARD)
        with contextlib.redirect_stdout(io.StringIO()):
            doc.cells[0].execution_count = None
            self.assertFalse(audit_book(doc, "missing"))
            doc.cells[0].execution_count = 1
            doc.cells[0].outputs = [stream(FONT_NOTICE + "\nGlyph 10 missing", "stderr")]
            self.assertFalse(audit_book(doc, "glyph"))

    def test_glob_expansion_for_windows_shells(self):
        from scripts.audit_notebook import _expand_paths

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.ipynb", Path(tmp) / "b.ipynb"
            a.write_text("{}", encoding="utf-8")
            b.write_text("{}", encoding="utf-8")
            self.assertEqual(_expand_paths([str(Path(tmp) / "*.ipynb")]), [str(a), str(b)])
            missing = str(Path(tmp) / "*.missing")
            self.assertEqual(_expand_paths([missing]), [missing])


class OutputChecks(unittest.TestCase):
    def test_chunks_timing_and_stderr(self):
        before = book(GUARD)
        after = copy.deepcopy(before)
        before.cells[0].outputs = [stream("score=5\nelapsed 0."), stream("3 s\n")]
        after.cells[0].outputs = [stream(FONT_NOTICE, "stderr"), stream("score=5\nelapsed 1.4 s\n")]
        timing = timing_pattern("elapsed {seconds} s")
        compare_outputs(before, after, timing=timing)
        with self.assertRaises(ValueError):
            compare_outputs(before, after)
        for text in ("score=6\nelapsed 1.4 s\n", "score=5\nelapsed 1.4 s extra\n"):
            after.cells[0].outputs = [stream(text)]
            with self.assertRaisesRegex(ValueError, "output differs"):
                compare_outputs(before, after, timing=timing)
        with self.assertRaises(ValueError):
            timing_pattern("{seconds}")
        after.cells[0].outputs = [stream(FONT_NOTICE + "\nOops", "stderr"), *before.cells[0].outputs]
        with self.assertRaises(ValueError):
            compare_outputs(before, after)

    def test_mime(self):
        before = book(GUARD)
        for mime in ("text/markdown", "text/html", "text/plain", "image/png"):
            with self.subTest(mime=mime):
                before.cells[0].outputs = [nb.v4.new_output("display_data", data={mime: "AAAA"})]
                after = copy.deepcopy(before)
                after.cells[0].outputs[0].data[mime] = "BBBB"
                with self.assertRaises(ValueError):
                    compare_outputs(before, after, strict_images=True)

    def test_volatile_ids_normalized_but_data_checked(self):
        before = book(GUARD)
        after = copy.deepcopy(before)
        before.cells[0].outputs = [
            nb.v4.new_output(
                "execute_result",
                execution_count=1,
                data={
                    "text/html": '<table id="table4652698368"><tr><td>0.998455</td></tr></table>',
                    "text/plain": "<Axes at 0x10a2b3c40>",
                },
            )
        ]
        after.cells[0].outputs = [
            nb.v4.new_output(
                "execute_result",
                execution_count=1,
                data={
                    "text/html": '<table id="table9988776655"><tr><td>0.998455</td></tr></table>',
                    "text/plain": "<Axes at 0x7ffeedcba0>",
                },
            )
        ]
        compare_outputs(before, after)
        with self.assertRaises(ValueError):
            compare_outputs(before, after, normalize_volatile=False)
        # Mutating an actual table number must still fail!
        after.cells[0].outputs[0].data["text/html"] = (
            '<table id="table9988776655"><tr><td>0.998456</td></tr></table>'
        )
        with self.assertRaises(ValueError):
            compare_outputs(before, after)

    def test_pair(self):
        left, right = book(GUARD, "print(5)"), book(GUARD, "print(5)")
        for doc, lang in [(left, "zh"), (right, "en")]:
            doc.cells.insert(1, locale_cell(lang))
        left.cells[1].source = "\n# zh\n" + left.cells[1].source
        check_pair(left, right)
        for src in ("LANG='zh'", "LANG='en'\nscore=6", "LANG=language()"):
            wrong = copy.deepcopy(right)
            wrong.cells[1].source = src
            with self.assertRaises(ValueError):
                check_pair(left, wrong)
        right.cells[-1].source = "print(6)"
        with self.assertRaises(ValueError):
            check_pair(left, right)
        right.cells[-1].source = "print(5)"
        for doc in (left, right):
            doc.cells[-1].metadata["r2n"] = {"role": "result"}
        right.cells[-1].outputs = [stream("6")]
        with self.assertRaises(ValueError):
            check_pair(left, right)

    def test_cold_and_warm(self):
        sample = book(
            GUARD,
            """from matplotlib import font_manager
import os
assert not os.listdir('.')
assert font_manager.fontManager.ttflist
print('ready')""",
        )
        sample.cells[1].outputs = [stream("ready\n")]
        for cold in (True, False):
            compare_outputs(sample, execute_clean(sample, cold=cold))


class DeliveryChecks(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "demo.ipynb"
            path.write_bytes(b"original")
            line = hashlib.sha256(b"original").hexdigest() + "  demo.ipynb\n"
            manifest = root / "SHA256SUMS"
            manifest.write_text(line, encoding="utf-8")
            self.assertEqual(snapshot(root, [], manifest), {"demo.ipynb": b"original"})
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                snapshot(root, [], manifest)
            for bad in (line * 2, line.replace("demo", "../demo"), "bad"):
                manifest.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    snapshot(root, [], manifest)

    def test_stale_rejected_before_pack(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            archive = Path(tmp) / "result.zip"
            doc = book(GUARD, "print('retained 5')")
            for src, msg in [
                ("print('retained 5')", "comparison FAIL"),
                ("raise RuntimeError('stale')", "replay FAIL"),
                ("import sys; sys.audit('socket.connect',None,None)", "replay FAIL"),
            ]:
                doc.cells[1].source = src
                doc.cells[1].outputs = [stream("retained 6\n")]
                with self.assertRaisesRegex(ValueError, msg):
                    verify({"test.ipynb": nb.writes(doc).encode()}, bundle=archive)
                self.assertFalse(archive.exists())

    def test_snapshot_archive(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            doc = book(GUARD, "print('retained 5')")
            doc.cells[1].outputs = [stream("retained 5\n")]
            raw = nb.writes(doc).encode()
            path = root / "test.ipynb"
            path.write_bytes(raw)
            entries = snapshot(root, [path])
            path.write_bytes(b"changed after snapshot")
            archive = root / "delivery.zip"
            with self.assertRaisesRegex(ValueError, "bound opening"):
                verify(entries, bundle=archive)
            self.assertFalse(archive.exists())
            verify(entries, bundle=archive, allow_unbound=True)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(z.read("test.ipynb"), raw)
                self.assertEqual(
                    z.read("SHA256SUMS").decode(), hashlib.sha256(raw).hexdigest() + "  test.ipynb\n"
                )
            original = archive.read_bytes()
            with self.assertRaises(FileExistsError):
                verify(entries, bundle=archive)
            self.assertEqual(original, archive.read_bytes())

    def test_lesson_builder_optional_claims_and_force(self):
        from scripts.lesson import build as build_lesson

        plain = build_lesson([nb.v4.new_markdown_cell("# Demo"), nb.v4.new_code_cell("print(2 + 2)")])
        self.assertEqual(plain.cells[1].execution_count, 1)
        self.assertEqual(plain.cells[1].outputs[0].text, "4\n")
        with self.assertRaisesRegex(ValueError, "bound opening"):
            build_lesson(
                [nb.v4.new_markdown_cell("# Demo"), nb.v4.new_code_cell("print(2 + 2)")],
                require_claims=True,
            )

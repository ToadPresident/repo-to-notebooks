"""Static audit fixtures. The strings never run in a Python kernel."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nbformat as nb

from scripts import audit_notebook, check_examples

GUARD = "'google.colab' in sys.modules"
RUN = "subprocess.run(['example'])"


class ProcessAuditTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "sample.ipynb"

    def notebook(self, *cells):
        code = [nb.v4.new_code_cell(source, execution_count=i)
                for i, source in enumerate(cells, start=1)]
        nb.write(nb.v4.new_notebook(cells=code), self.path)

    def check(self, expected, *cells):
        self.notebook(*cells)
        out = StringIO()
        with redirect_stdout(out):
            result = audit_notebook.audit(str(self.path))
        self.assertEqual(result, expected, out.getvalue())
        return out.getvalue()

    def test_cli_exits_one_for_mixed_guarded_and_unguarded_calls(self):
        self.notebook(f"import sys, subprocess\nif {GUARD}:\n    {RUN}\n{RUN}")
        r = subprocess.run([sys.executable, audit_notebook.__file__, self.path],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("cell [0] line 4: subprocess.run outside Colab guard", r.stdout)

    def test_comments_and_strings_are_neither_guards_nor_calls(self):
        for line in ["# google.colab", "s = 'google.colab'", "'google.colab'"]:
            with self.subTest(line=line):
                self.check(False, f"{line}\nimport subprocess\n{RUN}")
        report = self.check(True, "# google.colab and subprocess\ns = 'os.system(cmd)'")
        self.assertIn("first code cell is not a Colab guard", report)

    def test_inadequate_condition(self):
        for condition in [f"not ({GUARD})", f"{GUARD} or debug", "'google.colab' in other",
                          "'google.colab' not in sys.modules", "sys.modules", "'google.colab'"]:
            with self.subTest(condition=condition):
                self.check(False, f"import sys, subprocess\nif {condition}:\n    {RUN}")
        self.check(False, f"import sys, subprocess\nif {GUARD}:\n    pass\nelse:\n    {RUN}")
        self.check(False, f"import sys, subprocess\nif {RUN} and {GUARD}:\n    pass")

    def test_guards_with_aliases_nesting_and_negation(self):
        for src in [
            "import sys as s, subprocess as p\nif 'google.colab' in s.modules:\n    p.run([])",
            "from sys import modules as cache\nif 'google.colab' in cache:\n    import os\n    os.system('x')",
            f"import sys\nif debug and {GUARD}:\n    if confirm:\n        {RUN}",
            f"import sys\nif not ({GUARD}):\n    pass\nelse:\n    {RUN}",
            f"import sys\nif not ('google.colab' not in sys.modules):\n    {RUN}",
            f"import sys\n{RUN} if {GUARD} else None",
            f"import sys\n{GUARD} and {RUN}",
        ]:
            with self.subTest(src=src):
                self.assertIn("guarded subprocess cells: 1", self.check(True, src))

    def test_aliases_persist_across_cells_but_guards_do_not(self):
        for definitions, call in [
            ("import os as local", "local.system('x')"),
            ("from os import system as shell", "shell('x')"),
            ("from subprocess import check_call as go", "go([])"),
            ("import subprocess as sp\ngo = sp.Popen", "go([])"),
            (f"import sys\nif {GUARD}:\n    from subprocess import run as go", "go([])"),
            ("import subprocess as sp\nif debug:\n    sp = other", "sp.run([])"),
            ("import subprocess as sp\ndef f():\n    sp = other", "sp.run([])"),
            (f"import sys, subprocess as sp\nif {GUARD}:\n    sp = None", "sp.run([])"),
            ("import subprocess as sp\nif debug:\n    x = sp.call\nelse:\n    x = print", "x([])"),
            ("from subprocess import run as x\ny: object = x", "y([])"),
            ("import subprocess as sp\nx = sp.call if debug else print", "x([])"),
            ("import subprocess as sp\nx, y = print, sp.run", "y([])"),
            ("import subprocess as sp\n(y := sp.run)", "y([])"),
        ]:
            with self.subTest(call=call):
                self.assertIn("cell [1] line 1:", self.check(False, definitions, call))

    def test_aliases_reset_between_notebooks(self):
        self.check(False, "from os import system as send\nsend('x')")
        self.check(True, "send('x')")

    def test_malformed_python_fails_closed(self):
        report = self.check(False, f"if {GUARD}\n    {RUN}")
        self.assertIn("cell [0] line 1: cannot parse Python", report)


class SavedSuiteTest(unittest.TestCase):
    def test_missing_volume_fails_even_with_five_paths(self):
        with TemporaryDirectory() as temp, patch.object(check_examples, "ROOT", Path(temp)):
            folder = Path(temp) / "examples/notebooks"
            folder.mkdir(parents=True)
            missing = "03_classify.ipynb"
            for name in (check_examples.REQUIRED - {missing}) | {"extra.ipynb"}:
                (folder / name).touch()
            with patch("sys.stderr", StringIO()) as error, patch("subprocess.run") as run:
                self.assertEqual(check_examples.main(), 1)
                self.assertIn(missing, error.getvalue())
                run.assert_not_called()

    def test_any_gate_failure_sets_exit_status_and_other_checks_still_run(self):
        with patch.object(check_examples.subprocess, "run") as run:
            run.side_effect = [subprocess.CompletedProcess([], code) for code in (0, 1, 0, 0)]
            with patch("sys.stdout", StringIO()), patch("sys.stderr", StringIO()):
                self.assertEqual(check_examples.main(), 1)
        self.assertEqual(run.call_count, 4)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len([arg for arg in commands[0] if arg.endswith(".ipynb")]), 5)
        self.assertEqual([cmd[1] for cmd in commands], [
            "scripts/audit_notebook.py", "examples/check_parity.py",
            "examples/check_chain.py", "examples/check_anonymity.py",
        ])


if __name__ == "__main__":
    unittest.main()

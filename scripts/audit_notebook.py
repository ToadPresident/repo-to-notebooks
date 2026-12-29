#!/usr/bin/env python3
"""Static notebook auditor for the repo-to-notebooks skill.

Checks: nbformat validity, error outputs, glyph/findfont warnings, unexecuted
cells, platform-risk patterns, Colab guard, badge placeholder, figure count.

Usage:
    python audit_notebook.py notebook1.ipynb [notebook2.ipynb ...]

Exit code: 0 if all checks pass, 1 otherwise. Requires: nbformat.
Never executes code. Use verify_notebooks.py for replay and result comparison.
"""

from __future__ import annotations

import ast
import re
import sys

import nbformat

PLATFORM_PATTERNS = {
    "posix-import": r"^\s*(import|from)\s+(fcntl|pwd|grp|resource|termios|tty|posix)\b",
    "shell-magic": r"^\s*(!|%%bash|%%sh)",
    "fork": r"\bos\.fork\b",
    "hardcoded-path": r"/Users/|/home/[a-z]|C:\\\\",
    "device-literal": r"\.cuda\(|device\s*=\s*[\"'](cuda|mps)[\"']",
    "agg-backend": r"matplotlib\.use\(\s*[\"']Agg[\"']",
}
ENCODING_RE = re.compile(r"\bopen\(|\.read_text\(\s*\)")
GLYPH_RE = re.compile(r"Glyph|findfont")


def cell_texts(cell):
    texts = []
    for o in cell.get("outputs", []):
        t = o.get("text", "") or o.get("data", {}).get("text/plain", "")
        if isinstance(t, list):
            t = "".join(t)
        if t:
            texts.append(str(t))
        if o.get("output_type") == "error":
            texts.append("ERROR:" + o.get("ename", "") + ":" + o.get("evalue", ""))
    return texts


def colab_test(node):
    """Only accept a positive membership test required by the true branch."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return any(colab_test(term) for term in node.values)
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.In)
        and isinstance(node.left, ast.Constant)
        and node.left.value == "google.colab"
        and isinstance(node.comparators[0], ast.Attribute)
        and node.comparators[0].attr == "modules"
        and isinstance(node.comparators[0].value, ast.Name)
        and node.comparators[0].value.id == "sys"
    )


class ProcessCheck(ast.NodeVisitor):
    """Conservative check for direct process references and common import aliases."""

    def __init__(self):
        self.process = {"subprocess"}
        self.os = {"os"}
        self.guarded = False
        self.has_guard = False
        self.lines = set()
        self.allowed = False

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name in ("os", "subprocess"):
                names = self.os if alias.name == "os" else self.process
                names.add(alias.asname or alias.name)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if node.module == "subprocess" or (
                node.module == "os" and alias.name in ("system", "popen", "*")
            ):
                if alias.name == "*":
                    self.lines.add(node.lineno)
                self.process.add(alias.asname or alias.name)

    def visit_If(self, node):
        self.visit(node.test)
        outer = self.guarded
        self.guarded = outer or colab_test(node.test)
        self.has_guard |= self.guarded
        for stmt in node.body:
            self.visit(stmt)
        self.guarded = outer
        for stmt in node.orelse:
            self.visit(stmt)

    def _deferred(self, node):
        # A function defined in the branch can be called outside it later.
        outer = self.guarded
        self.guarded = False
        self.generic_visit(node)
        self.guarded = outer

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = visit_GeneratorExp = _deferred

    def reference(self, node):
        if self.guarded:
            self.allowed = True
        else:
            self.lines.add(node.lineno)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.process:
            self.reference(node)

    def visit_Attribute(self, node):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in self.os
            and node.attr in ("system", "popen")
        ):
            self.reference(node)
        self.generic_visit(node)


def audit(path: str) -> bool:
    try:
        book = nbformat.read(path, as_version=4)
    except (OSError, ValueError, nbformat.ValidationError) as exc:
        print(f"  FAIL  {path}: {exc}")
        return False
    return audit_book(book, path)


def audit_book(nb, path: str) -> bool:
    problems: list[str] = []
    notes: list[str] = []

    try:
        nbformat.validate(nb)
    except Exception as e:  # noqa: BLE001
        problems.append(f"nbformat.validate failed: {e}")

    code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    n_images = 0
    guarded_subprocess = 0
    processes = ProcessCheck()
    first_guard = False
    if not code_cells:
        problems.append("no executable cells")
    for i, c in code_cells:
        src = c.source
        if c.get("execution_count") is None:
            problems.append(f"cell [{i}] never executed")
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                problems.append(
                    f"cell [{i}] error output: {o.get('ename')}: {o.get('evalue', '')[:120]}"
                )
            if "image/png" in o.get("data", {}):
                n_images += 1
        for t in cell_texts(c):
            if GLYPH_RE.search(t):
                problems.append(f"cell [{i}] glyph/findfont warning in output")
        processes.lines.clear()
        processes.allowed = processes.has_guard = False
        try:
            processes.visit(ast.parse(src))
        except SyntaxError as exc:
            problems.append(f"cell [{i}] cannot check Python at line {exc.lineno}: {exc.msg}")
        if i == code_cells[0][0]:
            first_guard = processes.has_guard
        elif processes.allowed:
            problems.append(f"cell [{i}] process setup must be in the first code cell")
        for line in sorted(processes.lines):
            problems.append(f"cell [{i}] line {line}: process reference outside Colab guard")
        guarded_subprocess += int(processes.allowed)
        for name, pat in PLATFORM_PATTERNS.items():
            for ln in src.splitlines():
                if re.search(pat, ln):
                    problems.append(f"cell [{i}] platform risk ({name}): {ln.strip()[:100]}")
        for ln in src.splitlines():
            if ENCODING_RE.search(ln) and "encoding" not in ln and "BytesIO" not in ln:
                notes.append(f"cell [{i}] review encoding: {ln.strip()[:100]}")

    if not first_guard:
        notes.append("first code cell is not a Colab guard (add one for Colab readiness)")
    head = nb.cells[0].source if nb.cells else ""
    if "COLAB_URL_PLACEHOLDER" not in head and "colab.research.google.com" not in head:
        notes.append("no Colab badge/placeholder in header")

    print(f"== {path}: {len(nb.cells)} cells ({len(code_cells)} code), {n_images} figures")
    for p in problems:
        print(f"  FAIL  {p}")
    for n in notes:
        print(f"  note  {n}")
    if not problems:
        print(
            "  PASS  (0 errors, 0 glyph warnings, 0 platform hits"
            f"; guarded subprocess cells: {guarded_subprocess})"
        )
    return not problems


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    ok = True
    for path in sys.argv[1:]:
        ok = audit(path) and ok
    print("Static audit only. Replay and output comparison: NOT RUN.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

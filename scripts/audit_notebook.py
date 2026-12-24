#!/usr/bin/env python3
"""Generic notebook auditor for the repo-to-notebooks skill.

Checks: nbformat validity, error outputs, glyph/findfont warnings, unexecuted
cells, platform-risk patterns, Colab guard, badge placeholder, figure count.

Usage:
    python audit_notebook.py notebook1.ipynb [notebook2.ipynb ...]

Exit code: 0 if all checks pass, 1 otherwise. Requires: nbformat.
The process-call check parses Python without executing cells. It recognizes
direct calls and simple aliases under a sys.modules Colab membership test.
Dynamic dispatch and runtime notebook state require separate review.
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


class ProcessCalls(ast.NodeVisitor):
    """Follow simple imports and aliases in notebook order, with branch-local guards."""

    def __init__(self, aliases: dict[str, set[str]]):
        self.aliases = aliases
        self.guarded = False
        self.has_guard = False
        self.guarded_calls = 0
        self.violations: list[tuple[int, str]] = []

    def qualified(self, node: ast.AST) -> set[str]:
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, {node.id})
        if isinstance(node, ast.Attribute):
            return {f"{name}.{node.attr}" for name in self.qualified(node.value)}
        if isinstance(node, ast.IfExp):
            return self.qualified(node.body) | self.qualified(node.orelse)
        if isinstance(node, ast.NamedExpr):
            return self.qualified(node.value)
        return {""}

    def visit_Import(self, node: ast.Import):
        for item in node.names:
            root = item.name.split(".")[0]
            self.aliases[item.asname or root] = {item.name if item.asname else root}

    def visit_ImportFrom(self, node: ast.ImportFrom):
        for item in node.names:
            if item.name == "*" and node.module in {"os", "subprocess"}:
                self.violations.append((node.lineno, f"ambiguous star import from {node.module}"))
            else:
                self.aliases[item.asname or item.name] = {f"{node.module}.{item.name}"}

    def visit_Assign(self, node: ast.Assign):
        self.visit(node.value)
        for target in node.targets:
            self.assign(target, node.value)

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            self.aliases[target.id] = self.qualified(value)
        elif (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List))
              and len(target.elts) == len(value.elts)):
            for left, right in zip(target.elts, value.elts):
                self.assign(left, right)
        else:
            self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
            self.assign(node.target, node.value)

    def visit_NamedExpr(self, node: ast.NamedExpr):
        self.visit(node.value)
        self.assign(node.target, node.value)

    def implies_colab(self, test: ast.AST, truth: bool) -> bool:
        """Does reaching this branch require positive Colab membership?"""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.implies_colab(test.operand, not truth)
        if isinstance(test, ast.BoolOp):
            # For true AND or false OR, every operand must have the given
            # truth value. Otherwise any operand could have decided the outcome.
            combine = any if isinstance(test.op, ast.And) == truth else all
            return combine(self.implies_colab(part, truth) for part in test.values)
        return (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.left, ast.Constant) and test.left.value == "google.colab"
                and isinstance(test.ops[0], ast.In if truth else ast.NotIn)
                and self.qualified(test.comparators[0]) == {"sys.modules"})

    def branch(self, test, truth, statements):
        outer = self.guarded
        protected = self.implies_colab(test, truth)
        self.has_guard |= protected and bool(statements)
        self.guarded = outer or protected
        for statement in statements:
            self.visit(statement)
        self.guarded = outer

    def visit_If(self, node: ast.If):
        self.visit(node.test)
        # Either assignment can reach the following statement, including
        # when the other branch has no assignment at all.
        original = self.aliases.copy()
        self.branch(node.test, True, node.body)
        body = self.aliases
        self.aliases = original
        self.branch(node.test, False, node.orelse)
        for key in self.aliases.keys() | body.keys():
            self.aliases[key] = self.aliases.get(key, {key}) | body.get(key, {key})

    def visit_IfExp(self, node: ast.IfExp):
        self.visit(node.test)
        self.branch(node.test, True, [node.body])
        self.branch(node.test, False, [node.orelse])

    def visit_BoolOp(self, node: ast.BoolOp):
        outer = self.guarded
        for value in node.values:
            self.visit(value)
            self.guarded |= self.implies_colab(value, isinstance(node.op, ast.And))
        self.guarded = outer

    def visit_FunctionDef(self, node):
        outer = self.aliases
        self.aliases = outer.copy()
        self.generic_visit(node)
        self.aliases = outer

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call):
        for name in sorted(self.qualified(node.func)):
            if name != "os.system" and not name.startswith("subprocess."):
                continue
            if self.guarded:
                self.guarded_calls += 1
            else:
                self.violations.append((node.lineno, f"{name} outside Colab guard"))
            break
        self.generic_visit(node)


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


def audit(path: str) -> bool:
    nb = nbformat.read(path, as_version=4)
    problems: list[str] = []
    notes: list[str] = []

    try:
        nbformat.validate(nb)
    except Exception as e:  # noqa: BLE001
        problems.append(f"nbformat.validate failed: {e}")

    code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    n_images = 0
    guarded_subprocess = 0
    aliases: dict[str, set[str]] = {}
    first_guard = False
    for i, c in code_cells:
        src = c.source
        if c.get("execution_count") is None:
            problems.append(f"cell [{i}] never executed")
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                problems.append(f"cell [{i}] error output: {o.get('ename')}: {o.get('evalue', '')[:120]}")
            if "image/png" in o.get("data", {}):
                n_images += 1
        for t in cell_texts(c):
            if GLYPH_RE.search(t):
                problems.append(f"cell [{i}] glyph/findfont warning in output")
        try:
            tree = ast.parse(src)
        except SyntaxError as error:
            problems.append(f"cell [{i}] line {error.lineno}: cannot parse Python: {error.msg}")
        else:
            calls = ProcessCalls(aliases)
            calls.visit(tree)
            aliases = calls.aliases
            if i == code_cells[0][0]:
                first_guard = calls.has_guard
            guarded_subprocess += int(calls.guarded_calls > 0)
            for lineno, reason in calls.violations:
                problems.append(f"cell [{i}] line {lineno}: {reason}")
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
        print("  PASS  (0 errors, 0 glyph warnings, 0 platform hits"
              f"; guarded subprocess cells: {guarded_subprocess})")
    return not problems


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    ok = True
    for path in sys.argv[1:]:
        ok = audit(path) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

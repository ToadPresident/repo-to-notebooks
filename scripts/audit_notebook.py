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
import glob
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
DIST_TO_IMPORT = {
    "scikit-learn": "sklearn",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "beautifulsoup4": "bs4",
    "opencv-python": "cv2",
    "python-dateutil": "dateutil",
}


def normalize_dep_import(spec: str) -> str:
    """Map a requirement string like 'scikit-learn==1.6.1' to its root import name."""
    raw = re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0]
    lower = raw.lower()
    if lower in DIST_TO_IMPORT:
        return DIST_TO_IMPORT[lower]
    return lower.replace("-", "_")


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


def _qualified(node: ast.AST, aliases: dict[str, set[str]]) -> set[str]:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, {node.id})
    if isinstance(node, ast.Attribute):
        return {f"{name}.{node.attr}" for name in _qualified(node.value, aliases)}
    if isinstance(node, ast.IfExp):
        return _qualified(node.body, aliases) | _qualified(node.orelse, aliases)
    if isinstance(node, ast.NamedExpr):
        return _qualified(node.value, aliases)
    return {""}


def colab_test(node: ast.AST, aliases: dict[str, set[str]]) -> bool:
    """Only accept a positive membership test required by the true branch."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return any(colab_test(term, aliases) for term in node.values)
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.In)
        and isinstance(node.left, ast.Constant)
        and node.left.value == "google.colab"
        and _qualified(node.comparators[0], aliases) == {"sys.modules"}
    )


def _is_process_name(name: str) -> bool:
    return (
        name == "subprocess"
        or name.startswith("subprocess.")
        or name in ("os.system", "os.popen")
    )


class ProcessCheck(ast.NodeVisitor):
    """Track direct process references, import aliases, and variable rebindings across cells."""

    def __init__(self):
        self.aliases: dict[str, set[str]] = {}
        self.guarded = False
        self.has_guard = False
        self.lines: set[int] = set()
        self.allowed = False
        self.third_party_imports: set[str] = set()

    def _record_import(self, root_mod: str):
        if (
            not self.guarded
            and root_mod
            and root_mod not in sys.stdlib_module_names
            and root_mod not in ("builtins", "IPython")
        ):
            self.third_party_imports.add(root_mod)

    def _assign(self, target: ast.AST, value: ast.AST):
        if isinstance(target, ast.Name):
            self.aliases[target.id] = _qualified(value, self.aliases)
        elif (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
        ):
            for left, right in zip(target.elts, value.elts):
                self._assign(left, right)
        else:
            self.visit(target)

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            root = alias.name.split(".")[0]
            self._record_import(root)
            self.aliases[alias.asname or root] = {alias.name if alias.asname else root}

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.level == 0 and node.module:
            self._record_import(node.module.split(".")[0])
        for alias in node.names:
            if alias.name == "*" and node.module in ("os", "subprocess"):
                self.lines.add(node.lineno)
            elif node.module:
                self.aliases[alias.asname or alias.name] = {f"{node.module}.{alias.name}"}

    def visit_Assign(self, node: ast.Assign):
        self.visit(node.value)
        for target in node.targets:
            self._assign(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
            self._assign(node.target, node.value)

    def visit_NamedExpr(self, node: ast.NamedExpr):
        self.visit(node.value)
        self._assign(node.target, node.value)

    def visit_If(self, node: ast.If):
        self.visit(node.test)
        outer = self.guarded
        original = self.aliases.copy()
        self.guarded = outer or colab_test(node.test, self.aliases)
        self.has_guard |= self.guarded
        for stmt in node.body:
            self.visit(stmt)
        body_aliases = self.aliases
        self.aliases = original
        self.guarded = outer
        for stmt in node.orelse:
            self.visit(stmt)
        for key in self.aliases.keys() | body_aliases.keys():
            self.aliases[key] = self.aliases.get(key, {key}) | body_aliases.get(key, {key})

    def _deferred(self, node):
        # A function defined in the branch can be called outside it later.
        outer_guarded = self.guarded
        outer_aliases = self.aliases
        self.guarded = False
        self.aliases = outer_aliases.copy()
        self.generic_visit(node)
        self.guarded = outer_guarded
        self.aliases = outer_aliases

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _deferred
    visit_Lambda = visit_GeneratorExp = _deferred

    def reference(self, node):
        if self.guarded:
            self.allowed = True
        else:
            self.lines.add(node.lineno)

    def visit_Call(self, node: ast.Call):
        if any(_is_process_name(name) for name in _qualified(node.func, self.aliases)):
            self.reference(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Load) and any(
            _is_process_name(name) for name in self.aliases.get(node.id, {node.id})
        ):
            self.reference(node)

    def visit_Attribute(self, node: ast.Attribute):
        if any(_is_process_name(name) for name in _qualified(node, self.aliases)):
            self.reference(node)
        self.generic_visit(node)


def audit(path: str, *, declared_deps: list[str] | None = None) -> bool:
    try:
        book = nbformat.read(path, as_version=4)
    except (OSError, ValueError, nbformat.ValidationError) as exc:
        print(f"  FAIL  {path}: {exc}")
        return False
    return audit_book(book, path, declared_deps=declared_deps)


def audit_book(nb, path: str, *, declared_deps: list[str] | None = None) -> bool:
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

    meta_deps = nb.metadata.get("r2n_deps")
    req_list: list[str] | None = None
    opt_list: list[str] = []
    if declared_deps is not None:
        req_list = list(declared_deps)
    if isinstance(meta_deps, dict):
        if req_list is None and isinstance(meta_deps.get("required"), list):
            req_list = list(meta_deps["required"])
        if isinstance(meta_deps.get("optional"), list):
            opt_list = list(meta_deps["optional"])
    if req_list is not None or opt_list:
        req_imports = {normalize_dep_import(d) for d in (req_list or []) if d.strip()}
        opt_imports = {normalize_dep_import(d) for d in opt_list if d.strip()}
        for imp in sorted(processes.third_party_imports):
            if imp in opt_imports and imp not in req_imports:
                problems.append(
                    f"dependency mismatch: '{imp}' is declared optional but imported unconditionally"
                )
            elif req_list is not None and imp not in req_imports:
                problems.append(
                    f"dependency mismatch: unconditional third-party import '{imp}' missing from declared required dependencies"
                )

    print(f"== {path}: {len(nb.cells)} cells ({len(code_cells)} code), {n_images} figures")
    for p in problems:
        print(f"  FAIL  {p}")
    for n in notes:
        print(f"  note  {n}")
    if not problems:
        deps = ", ".join(sorted(processes.third_party_imports)) or "stdlib-only"
        print(
            "  PASS  (0 errors, 0 glyph warnings, 0 platform hits"
            f"; guarded subprocess cells: {guarded_subprocess}; imports: {deps})"
        )
    return not problems


def _expand_paths(args: list[str]) -> list[str]:
    paths: list[str] = []
    for raw in args:
        matches = sorted(glob.glob(raw)) if glob.has_magic(raw) else []
        paths.extend(matches or [raw])
    return paths


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    declared: list[str] | None = None
    args = list(sys.argv[1:])
    if len(args) >= 2 and args[0] == "--declared-deps":
        declared = [s.strip() for s in args[1].split(",") if s.strip()]
        args = args[2:]
    if not args:
        print(__doc__)
        return 2
    ok = True
    for path in _expand_paths(args):
        ok = audit(path, declared_deps=declared) and ok
    print("Static audit only. Replay and output comparison: NOT RUN.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

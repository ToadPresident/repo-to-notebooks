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
FONT_NOTICE = "Matplotlib is building the font cache; this may take a moment."
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_FONT_ASSERT_RE = re.compile(r"glyph|findfont|font|字体|字形", re.I)
_CJK_DISCLOSURE_RE = re.compile(
    r"字体|字形|fonts-noto-cjk|cjk|noto\s*sans|pingfang|yahei|simhei|heiti|hiragino|wqy|wenquanyi|system\s+font",
    re.I,
)
_PLOT_RENDER_RE = re.compile(
    r"\b(?:subplots|figure|plot|scatter|bar|barh|hist|imshow|savefig|show|draw)\s*\(|show_fig\(|_show_checked\("
)
_FENCED_BLOCK_RE = re.compile(r"```.*?```|~~~.*?~~~", re.S)
DIST_TO_IMPORT = {
    "scikit-learn": "sklearn",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "beautifulsoup4": "bs4",
    "opencv-python": "cv2",
    "python-dateutil": "dateutil",
}
IMPORT_TO_PROSE_NAMES: dict[str, tuple[str, ...]] = {
    "sklearn": ("sklearn", "scikit-learn"),
    "PIL": ("pil", "pillow"),
    "yaml": ("yaml", "pyyaml"),
    "bs4": ("bs4", "beautifulsoup", "beautifulsoup4"),
    "cv2": ("cv2", "opencv", "opencv-python"),
    "dateutil": ("dateutil", "python-dateutil"),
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


def _unexpected_stderr(cell) -> list[str]:
    """Return non-empty stderr lines other than the benign Matplotlib font-cache notice."""
    lines: list[str] = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream" and o.get("name") == "stderr":
            raw = o.get("text", "")
            if isinstance(raw, list):
                raw = "".join(raw)
            for ln in str(raw).splitlines():
                stripped = ln.strip()
                if stripped and stripped != FONT_NOTICE:
                    lines.append(stripped)
    return lines


def _stmt_has_font_fail(node: ast.AST) -> bool:
    """True if an Assert or Raise statement enforces a font/glyph check."""
    if not isinstance(node, (ast.Assert, ast.Raise)):
        return False
    return bool(_FONT_ASSERT_RE.search(ast.unparse(node)))


def _top_level_font_fails(tree: ast.Module) -> bool:
    """Detect top-level (outside def/class) font/glyph assertions or raises."""
    def _scan(stmts: list[ast.stmt]) -> bool:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if _stmt_has_font_fail(stmt):
                return True
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list) and _scan(sub):
                    return True
            if isinstance(stmt, ast.Try):
                for h in stmt.handlers:
                    if _scan(h.body):
                        return True
        return False

    return _scan(tree.body)


def _cell_has_cjk_str(tree: ast.Module) -> bool:
    """True if any string literal in a code cell contains CJK characters."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _CJK_RE.search(node.value):
                return True
    return False


def _detect_locale(code_cells: list[tuple[int, object]]) -> str | None:
    for _, cell in code_cells:
        if cell.metadata.get("r2n", {}).get("role") == "locale":
            m = re.search(r"""LANG\s*=\s*['"]([a-z]{2})['"]""", cell.source)
            if m:
                return m.group(1)
    return None


def _check_prose_dep_contradictions(
    md_cells: list[tuple[int, object]], third_party_imports: set[str]
) -> list[str]:
    """Flag Markdown claiming an unconditionally imported package is optional/skippable."""
    problems: list[str] = []
    if not third_party_imports:
        return problems
    for idx, cell in md_cells:
        prose = _FENCED_BLOCK_RE.sub(" ", cell.source)
        for seg in re.split(r"[\n。！？!?;；]", prose):
            seg_clean = seg.strip()
            if not seg_clean or "colab" in seg_clean.lower():
                continue
            for imp in sorted(third_party_imports):
                names = IMPORT_TO_PROSE_NAMES.get(imp, (imp,))
                pkg_re = r"(?:`?" + "|".join(re.escape(n) for n in names) + r"`?)"
                # Guard ASCII word boundaries around package names
                pkg_pat = r"(?<![A-Za-z0-9_])" + pkg_re + r"(?![A-Za-z0-9_])"
                if not re.search(pkg_pat, seg_clean, re.I):
                    continue
                if re.search(r"\bnot\s+optional\b|非可选", seg_clean, re.I):
                    continue
                zh_opt = (
                    re.search(
                        r"(?:若不安装|不安装|如果不安装|若无|如果没有|没有|缺少)\s*"
                        + pkg_pat
                        + r".*?(?:可跳过|跳过|仍可|不影响|照常|继续)",
                        seg_clean,
                        re.I,
                    )
                    or re.search(
                        pkg_pat + r"[^，,]{0,16}(?:是可选|为可选|可选依赖|非必需|非必须|可跳过)",
                        seg_clean,
                        re.I,
                    )
                    or re.search(
                        r"(?:可选依赖|可选包|非必需|可跳过)[^，,]{0,16}" + pkg_pat,
                        seg_clean,
                        re.I,
                    )
                )
                en_opt = (
                    re.search(
                        r"\b(?:without|if\s+missing|if\s+not\s+installed)\b[^,.;]{0,25}"
                        + pkg_pat
                        + r".*?\b(?:skip|still\s+run|optional|continue|omit)\b",
                        seg_clean,
                        re.I,
                    )
                    or re.search(
                        pkg_pat + r"\s+(?:is\s+)?(?:optional|not\s+required|not\s+needed)\b",
                        seg_clean,
                        re.I,
                    )
                    or re.search(
                        r"\boptional\s+(?:dependency|dependencies|package|packages|plot|plotting)\b[^.;]{0,30}"
                        + pkg_pat,
                        seg_clean,
                        re.I,
                    )
                )
                if zh_opt or en_opt:
                    problems.append(
                        f"cell [{idx}] dependency contradiction: prose describes '{imp}' as optional/skippable, "
                        "but code imports it unconditionally"
                    )
                    break
    return problems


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
    md_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "markdown"]
    n_images = 0
    guarded_subprocess = 0
    processes = ProcessCheck()
    first_guard = False
    seen_plot_render = False
    has_font_gate = False
    has_cjk_code = False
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
        has_glyph_out = False
        for t in cell_texts(c):
            if GLYPH_RE.search(t):
                problems.append(f"cell [{i}] glyph/findfont warning in output")
                has_glyph_out = True
        if not has_glyph_out:
            stderr_lines = _unexpected_stderr(c)
            if stderr_lines:
                problems.append(f"cell [{i}] unexpected stderr output: {stderr_lines[0][:120]}")
        processes.lines.clear()
        processes.allowed = processes.has_guard = False
        tree = None
        try:
            tree = ast.parse(src)
            processes.visit(tree)
        except SyntaxError as exc:
            problems.append(f"cell [{i}] cannot check Python at line {exc.lineno}: {exc.msg}")
        if tree is not None:
            if _PLOT_RENDER_RE.search(src):
                seen_plot_render = True
            if _top_level_font_fails(tree) and not seen_plot_render:
                problems.append(
                    f"cell [{i}] top-level font/glyph assertion before plotting blocks non-plotting usage "
                    "(check glyphs inside figure rendering instead)"
                )
            if "assert_no_glyph_warnings(" in src or any(
                _stmt_has_font_fail(node) for node in ast.walk(tree)
            ):
                has_font_gate = True
            if _cell_has_cjk_str(tree):
                has_cjk_code = True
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

    locale = _detect_locale(code_cells)
    needs_cjk_disclosure = has_font_gate and (
        locale == "zh" or (locale is None and has_cjk_code)
    )
    if needs_cjk_disclosure:
        md_all = "\n".join(c.source for _, c in md_cells)
        if not _CJK_DISCLOSURE_RE.search(md_all):
            problems.append(
                "undeclared system CJK font dependency: notebook enforces a font/glyph gate on CJK text "
                "without documenting the CJK font prerequisite in Markdown (e.g. fonts-noto-cjk on Linux)"
            )

    problems.extend(_check_prose_dep_contradictions(md_cells, processes.third_party_imports))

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

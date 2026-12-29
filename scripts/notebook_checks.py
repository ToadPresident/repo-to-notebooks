"""Shared builder and verifier checks. Only execute notebooks you trust."""

from __future__ import annotations

import ast
import copy
import hashlib
import os
import re
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

if __package__:
    from .claims import check_claim_pair
else:
    from claims import check_claim_pair

FONT_NOTICE = "Matplotlib is building the font cache; this may take a moment."
# Volatile runtime identifiers that legitimately change between fresh kernels
# without changing scientific data (e.g., Astropy HTML table object IDs, Python
# object repr memory addresses, and Plotly/Altair DOM UUIDs).
_VOLATILE_HTML_TABLE_ID = re.compile(r'(<table\b[^>]*\bid=["\'])table\d{6,}(["\'])')
_VOLATILE_HTML_UUID = re.compile(
    r'(\bid=["\'])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(["\'])'
)
_VOLATILE_ADDR = re.compile(r"( at )0x[0-9a-fA-F]{6,}(?=[>,\s\)])")


def _scrub_volatile(text: str, *, html: bool = False) -> str:
    text = _VOLATILE_ADDR.sub(r"\1<addr>", text)
    if html:
        text = _VOLATILE_HTML_TABLE_ID.sub(r"\1table<id>\2", text)
        text = _VOLATILE_HTML_UUID.sub(r"\1<uuid>\2", text)
    return text
# The hook is a reproducibility check, not a sandbox. It runs in the kernel.
PRELUDE = """
import sys
if not __debug__:
    raise RuntimeError("Notebook assertions must be enabled")
def _r2n_offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
                 "socket.gethostbyaddr", "socket.sendto"}:
        raise RuntimeError("Offline replay blocked " + event)
sys.addaudithook(_r2n_offline)
del _r2n_offline
"""


def execute_clean(book, *, timeout=600, cold=False):
    """Run a copy with no saved outputs in a new kernel and empty working directory."""
    fresh = copy.deepcopy(book)
    for cell in fresh.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    # Keep hook imports out of the student namespace (e.g. a missing import sys must fail).
    fresh.cells.insert(0, nbformat.v4.new_code_cell(f"exec({PRELUDE!r}, {{}})"))
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp) / "work"
        cwd.mkdir()
        env = dict(os.environ, PYTHONPATH="", PYTHONOPTIMIZE="", PYTHONDONTWRITEBYTECODE="1")
        if cold:
            env["MPLCONFIGDIR"] = str(Path(tmp) / "mpl")
        NotebookClient(
            fresh, kernel_name="python3", timeout=timeout, record_timing=False, force_raise_errors=True
        ).execute(cwd=str(cwd), env=env)
    fresh.cells.pop(0)
    run_index = 0
    for i, cell in enumerate(fresh.cells):
        if cell.cell_type != "code":
            continue
        if cell.execution_count is None:
            raise ValueError(f"cell [{i}] was skipped")
        run_index += 1
        cell.execution_count = run_index
        # Do not save a transient first-use status as an experiment result.
        cleaned = []
        for o in cell.outputs:
            if font_notice(o):
                continue
            if o.output_type == "execute_result" and "execution_count" in o:
                o.execution_count = run_index
            cleaned.append(o)
        cell.outputs = cleaned
    nbformat.validate(fresh)
    return fresh


def font_notice(output):
    return (
        output.output_type == "stream"
        and output.name == "stderr"
        and output.text.strip() == FONT_NOTICE
    )


def outputs(cell, *, timing=None, strict_images=False, normalize_volatile=True):
    """Preserve output order. Transport can split one print into several streams."""
    rows = []
    for out in cell.outputs:
        kind = out.output_type
        if font_notice(out):
            continue
        if kind == "stream":
            if rows and rows[-1][0] == out.name:
                rows[-1][1] += out.text
            else:
                rows.append([out.name, out.text])
        elif kind in ("execute_result", "display_data"):
            data = dict(out.data)
            for mime in ("image/png", "image/jpeg"):
                if mime in data:
                    if not data[mime]:
                        raise ValueError(f"empty {mime}")
                    data[mime] = (
                        hashlib.sha256(data[mime].encode()).hexdigest() if strict_images else "<image>"
                    )
            if normalize_volatile:
                for mime, val in list(data.items()):
                    if isinstance(val, str) and mime in ("text/plain", "text/html", "text/markdown"):
                        data[mime] = _scrub_volatile(val, html=(mime == "text/html"))
            rows.append([kind, data])
        else:
            raise ValueError(f"unexpected output: {kind}")
    for row in rows:
        if row[0] not in ("stdout", "stderr"):
            continue
        if normalize_volatile:
            row[1] = _scrub_volatile(row[1])
        if row[0] == "stdout" and timing:
            row[1] = timing.sub("<elapsed>", row[1])
    return rows


def timing_pattern(template):
    """One explicit, whole-line exception for elapsed seconds, never a free-form regex."""
    if (
        template.count("{seconds}") != 1
        or not template.replace("{seconds}", "").strip()
        or "\n" in template
    ):
        raise ValueError("use one named timing line containing {seconds}")
    left, right = template.split("{seconds}")
    return re.compile(
        "^" + re.escape(left) + r"[0-9]+(?:\.[0-9]+)?" + re.escape(right) + "$", re.MULTILINE
    )


def compare_outputs(saved, fresh, **options):
    if len(saved.cells) != len(fresh.cells):
        raise ValueError("cell count changed")
    for i, (a, b) in enumerate(zip(saved.cells, fresh.cells)):
        if a.cell_type != b.cell_type or a.source != b.source or a.get("id") != b.get("id"):
            raise ValueError(f"cell [{i}] changed during replay")
        if a.cell_type != "code":
            continue
        old, new = outputs(a, **options), outputs(b, **options)
        if old != new:
            # Point directly to the mismatch without dumping whole payloads.
            x, y = repr(old), repr(new)
            pos = next((n for n, (s, t) in enumerate(zip(x, y)) if s != t), min(len(x), len(y)))
            start = max(0, pos - 24)
            raise ValueError(
                f"cell [{i}] id={a.get('id')} output differs: "
                f"saved {x[start : pos + 50]} / replay {y[start : pos + 50]}"
            )


def locale_cell(lang):
    """Insert this literal cell once, before any localized display code."""
    if lang not in ("zh", "en"):
        raise ValueError(lang)
    return nbformat.v4.new_code_cell(f"LANG = {lang!r}", metadata={"r2n": {"role": "locale"}})


def _literal(source, name):
    body = ast.parse(source).body
    if (
        len(body) != 1
        or not isinstance(body[0], ast.Assign)
        or len(body[0].targets) != 1
        or not isinstance(body[0].targets[0], ast.Name)
        or body[0].targets[0].id != name
    ):
        raise ValueError(f"expected one literal {name} assignment")
    return ast.literal_eval(body[0].value)


def _catalog(source):
    labels = _literal(source, "LABELS")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("expected a nonempty LABELS dictionary")
    shape = {}
    for key, val in labels.items():
        if isinstance(val, str):
            shape[key] = "text"
        elif isinstance(val, list) and all(isinstance(s, str) for s in val):
            shape[key] = len(val)
        else:
            raise ValueError(f"non-text label {key}")
    return shape


def _replace_ast_span(lines: list[str], node: ast.AST, replacement: str) -> str:
    start_row, start_col = node.lineno - 1, node.col_offset
    end_row, end_col = node.end_lineno - 1, node.end_col_offset
    prefix = lines[start_row][:start_col]
    suffix = lines[end_row][end_col:]
    new_lines = lines[:start_row] + [prefix + replacement + suffix] + lines[end_row + 1 :]
    return "\n".join(new_lines)


def mutate_assignments(source: str, overrides: dict) -> str:
    """Replace top-level scalar/literal variable assignments in an exercise cell via AST."""
    if not isinstance(overrides, dict) or not overrides:
        raise ValueError("exercise mutation overrides must be a nonempty dict")
    tree = ast.parse(source)
    targets: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            targets.setdefault(stmt.targets[0].id, stmt.value)
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            targets.setdefault(stmt.target.id, stmt.value)
    missing = [name for name in overrides if name not in targets]
    if missing:
        raise ValueError(
            f"exercise parameter(s) not assigned at top level: {', '.join(missing)}"
        )
    # Apply edits from bottom to top so earlier spans stay valid.
    edits = sorted(
        [(targets[name], repr(val)) for name, val in overrides.items()],
        key=lambda item: (item[0].lineno, item[0].col_offset),
        reverse=True,
    )
    updated = source
    for node, repl in edits:
        updated = _replace_ast_span(updated.splitlines(), node, repl)
    ast.parse(updated)
    return updated


def verify_exercises(book, *, timeout=600, cold=False, required=False) -> list[tuple[int, int]]:
    """Run every declared exercise mutation in a clean kernel to catch hardcoded assertions."""
    found: list[tuple[int, int]] = []
    for i, cell in enumerate(book.cells):
        meta = cell.metadata.get("r2n", {})
        if meta.get("role") != "exercise":
            continue
        if cell.cell_type != "code":
            raise ValueError(f"cell [{i}] exercise role must be on a code cell")
        specs = meta.get("try")
        if not isinstance(specs, list) or not specs:
            raise ValueError(f"cell [{i}] exercise cell missing nonempty metadata.r2n.try list")
        for idx, overrides in enumerate(specs, 1):
            mutated_src = mutate_assignments(cell.source, overrides)
            sub = copy.deepcopy(book)
            sub.cells = sub.cells[: i + 1]
            sub.cells[i].source = mutated_src
            try:
                execute_clean(sub, timeout=timeout, cold=cold)
            except Exception as exc:
                raise ValueError(
                    f"cell [{i}] exercise mutation #{idx} ({overrides}) failed: {str(exc)[-800:]}"
                ) from exc
        found.append((i, len(specs)))
    if required and not found:
        raise ValueError("no exercise cell with metadata.r2n.role == 'exercise' found")
    return found


def check_pair(zh, en):
    """Allow only literal locale/catalog differences. Keep method and data code shared."""
    if len(zh.cells) != len(en.cells):
        raise ValueError("bilingual cell counts differ")
    check_claim_pair(zh, en)
    selectors = 0
    catalogs = 0
    for i, (a, b) in enumerate(zip(zh.cells, en.cells)):
        role = a.metadata.get("r2n", {}).get("role")
        if a.cell_type != b.cell_type or role != b.metadata.get("r2n", {}).get("role"):
            raise ValueError(f"cell [{i}] bilingual structure differs")
        if a.cell_type != "code":
            continue
        if role == "locale":
            selectors += 1
            if (_literal(a.source, "LANG"), _literal(b.source, "LANG")) != ("zh", "en"):
                raise ValueError(f"cell [{i}] wrong locale")
        elif role == "catalog":
            catalogs += 1
            if _catalog(a.source) != _catalog(b.source):
                raise ValueError(f"cell [{i}] label catalog shapes differ")
        elif role == "slice":
            if a.source != b.source:
                raise ValueError(f"cell [{i}] translated source slice")
        elif ast.dump(ast.parse(a.source)) != ast.dump(ast.parse(b.source)):
            raise ValueError(f"cell [{i}] bilingual computation differs")
        if role == "exercise" and a.metadata.get("r2n", {}).get("try") != b.metadata.get("r2n", {}).get("try"):
            raise ValueError(f"cell [{i}] bilingual exercise mutations differ")
        if role in ("result", "evidence") and outputs(a) != outputs(b):
            raise ValueError(f"cell [{i}] bilingual results differ")
    if not (selectors or catalogs):
        raise ValueError("use an explicit locale cell or LABELS catalog in a bilingual pair")
    if selectors > 1:
        raise ValueError("multiple locale cells")

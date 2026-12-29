#!/usr/bin/env python3
"""Verify explicit Python source citations in Markdown cells against a repo or module.

Checks citations of the form:
  - `path/to/file.py:123` or `file.py:120-145` (file exists, lines in bounds)
  - `path/to/file.py:symbol` or `file.py:Class.method` (symbol exists in file AST)
  - Adjacent symbol + line citations like `fit` (`_data.py:1036`): verifies the
    named symbol actually encloses the cited line number.

Usage:
    python scripts/check_sources.py --repo /path/to/repo lesson.ipynb
    python scripts/check_sources.py --module sklearn lesson.ipynb
"""

from __future__ import annotations

import argparse
import ast
import glob
import re
import sys
from pathlib import Path

import nbformat

if __package__:
    from .scout import SKIP_DIRS, index_file, resolve_module_root
else:
    from scout import SKIP_DIRS, index_file, resolve_module_root

# Match explicit .py citations with line, line-range, or :symbol suffix inside backticks or text.
LINE_CITE_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_./-]+\.py):L?(\d+)(?:[-–]L?(\d+))?(?![A-Za-z0-9_])"
)
SYM_CITE_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_./-]+\.py):([A-Za-z_][A-Za-z0-9_.]*)"
)
# Detect a symbol explicitly paired with a line citation, e.g. `partial_fit` (`_data.py:1036`)
PAIRED_SYM_RE = re.compile(
    r"`([A-Za-z_][A-Za-z0-9_.]*)`\s*[\(（]\s*`?([A-Za-z0-9_./-]+\.py):L?(\d+)(?:[-–]L?(\d+))?`?\s*[\)）]"
)


def _index_repo_files(root: Path) -> dict[str, list[Path]]:
    by_suffix: dict[str, list[Path]] = {}
    files = [root] if root.is_file() else [
        p
        for p in sorted(root.rglob("*.py"))
        if not any(part in SKIP_DIRS for part in p.relative_to(root).parts)
    ]
    for path in files:
        rel = path.name if path == root else path.relative_to(root).as_posix()
        variants = [Path(rel).parts]
        if root.is_dir():
            variants.append((root.name, *Path(rel).parts))
        for parts in variants:
            # Index every trailing subpath (e.g. "_data.py", "preprocessing/_data.py", "sklearn/preprocessing/_data.py")
            for i in range(len(parts)):
                key = "/".join(parts[i:])
                bucket = by_suffix.setdefault(key, [])
                if path not in bucket:
                    bucket.append(path)
    return by_suffix


def _enclosing_symbols(entries: list[dict], start: int, end: int) -> list[dict]:
    """Return all AST definitions that fully contain [start, end], innermost last."""
    hits = [e for e in entries if e["start"] <= start and end <= e["end"]]
    hits.sort(key=lambda e: (e["end"] - e["start"]), reverse=True)
    return hits


def _symbol_matches(sym: str, entries: list[dict]) -> bool:
    """Match dotted Class.method strictly by qualname; bare names match name or qualname."""
    if "." in sym:
        return any(e["qualname"] == sym for e in entries)
    return any(e["name"] == sym or e["qualname"] == sym for e in entries)


def check_sources(book, root: Path) -> tuple[list[str], list[str]]:
    """Return (problems, verified_citations) for all explicit .py citations in Markdown."""
    by_suffix = _index_repo_files(root)
    cache_lines: dict[Path, int] = {}
    cache_entries: dict[Path, list[dict]] = {}

    def _file_info(path: Path) -> tuple[int, list[dict]]:
        if path not in cache_lines:
            text = path.read_text(encoding="utf-8", errors="replace")
            cache_lines[path] = len(text.splitlines())
            cache_entries[path] = index_file(path, root)
        return cache_lines[path], cache_entries[path]

    problems: list[str] = []
    verified: list[str] = []

    for idx, cell in enumerate(book.cells):
        if cell.cell_type != "markdown":
            continue
        src = cell.source
        # Strip fenced code blocks so example snippets aren't misread as citations.
        clean = re.sub(r"```.*?```", "", src, flags=re.DOTALL)

        # 1. Paired symbol + file:line citations (strongest check: symbol must match enclosing def)
        paired_spans: set[tuple[str, int]] = set()
        for m in PAIRED_SYM_RE.finditer(clean):
            sym, fname, s_str, e_str = m.group(1), m.group(2), m.group(3), m.group(4)
            start, end = int(s_str), int(e_str or s_str)
            paired_spans.add((fname, start))
            candidates = by_suffix.get(fname, [])
            if not candidates:
                problems.append(f"cell [{idx}]: cited file not found: {fname}")
                continue
            matched_any = False
            actual_syms: list[str] = []
            for path in candidates:
                n_lines, entries = _file_info(path)
                if start < 1 or end > n_lines or start > end:
                    continue
                enclosing = _enclosing_symbols(entries, start, end)
                if _symbol_matches(sym, enclosing):
                    matched_any = True
                    verified.append(f"{fname}:{start}" + (f"-{end}" if e_str else "") + f" ({sym})")
                    break
                actual_syms.extend(e["qualname"] for e in enclosing[-2:])
            if not matched_any:
                where = ", ".join(dict.fromkeys(actual_syms)) or "module top-level / spans multiple definitions"
                problems.append(
                    f"cell [{idx}]: `{sym}` does not enclose `{fname}:{start}"
                    + (f"-{end}" if e_str else "")
                    + f"` (enclosing: {where})"
                )

        # 2. Standalone file.py:line(-end) citations
        for m in LINE_CITE_RE.finditer(clean):
            fname, s_str, e_str = m.group(1), m.group(2), m.group(3)
            start, end = int(s_str), int(e_str or s_str)
            if (fname, start) in paired_spans:
                continue
            candidates = by_suffix.get(fname, [])
            if not candidates:
                problems.append(f"cell [{idx}]: cited file not found: {fname}")
                continue
            ok_path = None
            max_lines = 0
            for path in candidates:
                n_lines, entries = _file_info(path)
                max_lines = max(max_lines, n_lines)
                if 1 <= start <= end <= n_lines:
                    ok_path = path
                    enclosing = _enclosing_symbols(entries, start, end)
                    owner = enclosing[-1]["qualname"] if enclosing else "top-level"
                    verified.append(f"{fname}:{start}" + (f"-{end}" if e_str else "") + f" [{owner}]")
                    break
            if ok_path is None:
                problems.append(
                    f"cell [{idx}]: line range `{fname}:{start}-{end}` out of bounds (max {max_lines} lines)"
                )

        # 3. file.py:symbol citations (excluding L123 line refs matched above)
        for m in SYM_CITE_RE.finditer(clean):
            fname, sym = m.group(1), m.group(2)
            if re.fullmatch(r"L?\d+", sym):
                continue
            candidates = by_suffix.get(fname, [])
            if not candidates:
                problems.append(f"cell [{idx}]: cited file not found: {fname}")
                continue
            found = False
            for path in candidates:
                _, entries = _file_info(path)
                if _symbol_matches(sym, entries):
                    found = True
                    verified.append(f"{fname}:{sym}")
                    break
            if not found:
                problems.append(f"cell [{idx}]: symbol `{sym}` not found in `{fname}`")

    return problems, verified


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", type=Path, help="local repository directory or .py file")
    src.add_argument("--module", help="installed Python package/module name")
    cli.add_argument("notebooks", nargs="+", help="notebook path(s) or glob pattern(s)")
    cli.add_argument(
        "--require-citations",
        action="store_true",
        help="fail if a notebook has zero explicit .py citations",
    )
    args = cli.parse_args()
    try:
        if args.module:
            root, _ = resolve_module_root(args.module)
        else:
            root = args.repo.resolve()
            if not root.exists():
                raise ValueError(f"repo path not found: {root}")
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    paths: list[str] = []
    for raw in args.notebooks:
        matches = sorted(glob.glob(raw)) if glob.has_magic(raw) else []
        paths.extend(matches or [raw])

    ok = True
    for p in paths:
        try:
            book = nbformat.read(p, as_version=4)
        except Exception as exc:
            print(f"  FAIL  {p}: {exc}")
            ok = False
            continue
        problems, verified = check_sources(book, root)
        if not verified and not problems:
            print(f"== {p}: 0 explicit .py citations found — NOT CHECKED")
            if args.require_citations:
                print("  FAIL  no verifiable .py citations found (--require-citations)")
                ok = False
            continue
        print(f"== {p}: {len(verified)} source citation(s) verified")
        for v in verified:
            print(f"  ok    {v}")
        for prob in problems:
            print(f"  FAIL  {prob}")
        if problems:
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

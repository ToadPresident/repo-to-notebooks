#!/usr/bin/env python3
"""Fast AST scout for repositories and installed Python modules.

Extracts exact file:start-end line ranges, signatures with verbatim default
values, enclosing classes, and matching upstream test functions without
executing arbitrary repo code.

Usage:
    python scripts/scout.py /path/to/repo --symbol Pelt --symbol CostL2
    python scripts/scout.py --module sklearn.preprocessing._data --symbol StandardScaler
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    "build",
    "dist",
    "site-packages",
}

IMPORT_TO_DIST = {
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
}


def _format_arg(arg: ast.arg, default: ast.expr | None) -> str:
    text = arg.arg
    if default is not None:
        text += "=" + ast.unparse(default)
    return text


def format_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    a = node.args
    parts: list[str] = []
    pos = list(a.posonlyargs) + list(a.args)
    pad = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for i, (arg, default) in enumerate(zip(pos, pad)):
        parts.append(_format_arg(arg, default))
        if a.posonlyargs and i == len(a.posonlyargs) - 1:
            parts.append("/")
    if a.vararg:
        parts.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        parts.append("*")
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        parts.append(_format_arg(arg, default))
    if a.kwarg:
        parts.append("**" + a.kwarg.arg)
    return f"({', '.join(parts)})"


def _iter_py_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix == ".py" else []
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        files.append(path)
    return files


def index_file(path: Path, base: Path) -> list[dict]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return []
    rel = path.name if path == base else path.relative_to(base).as_posix()
    entries: list[dict] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            entries.append(
                {
                    "kind": "function",
                    "name": node.name,
                    "qualname": node.name,
                    "file": rel,
                    "start": start,
                    "end": node.end_lineno or node.lineno,
                    "signature": format_signature(node),
                }
            )
        elif isinstance(node, ast.ClassDef):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            entries.append(
                {
                    "kind": "class",
                    "name": node.name,
                    "qualname": node.name,
                    "file": rel,
                    "start": start,
                    "end": node.end_lineno or node.lineno,
                    "signature": "",
                }
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    mstart = min([item.lineno] + [d.lineno for d in item.decorator_list])
                    entries.append(
                        {
                            "kind": "method",
                            "name": item.name,
                            "qualname": f"{node.name}.{item.name}",
                            "file": rel,
                            "start": mstart,
                            "end": item.end_lineno or item.lineno,
                            "signature": format_signature(item),
                        }
                    )
    return entries


def _is_test_path(rel: str) -> bool:
    parts = Path(rel).parts
    return any(p in ("test", "tests") for p in parts) or Path(rel).name.startswith("test_")


def find_tests(files: list[Path], base: Path, symbol: str, limit: int = 5) -> list[str]:
    needle = symbol.split(".")[-1]
    hits: list[str] = []
    for path in files:
        rel = path.name if path == base else path.relative_to(base).as_posix()
        if not _is_test_path(rel):
            continue
        try:
            src = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if needle not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        lines = src.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                chunk = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
                if needle in chunk:
                    hits.append(f"{rel}:{node.lineno} ({node.name})")
                    if len(hits) >= limit:
                        return hits
    return hits


def resolve_module_root(module_name: str) -> tuple[Path, str]:
    spec = importlib.util.find_spec(module_name)
    if spec is None or not spec.origin:
        raise ValueError(f"cannot locate Python module {module_name!r}")
    origin = Path(spec.origin).resolve()
    root = origin.parent if origin.name == "__init__.py" else origin
    top = module_name.split(".")[0]
    version = ""
    dist_name = IMPORT_TO_DIST.get(top, top)
    try:
        version = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        dists = importlib.metadata.packages_distributions().get(top, [])
        if dists:
            try:
                version = importlib.metadata.version(dists[0])
            except Exception:
                pass
    except Exception:
        pass
    return root, version


def git_revision(root: Path) -> str:
    if not root.is_dir():
        return ""
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def scout(
    root: Path,
    symbols: list[str] | None = None,
    *,
    version: str = "",
    max_tests: int = 5,
) -> dict:
    files = _iter_py_files(root)
    licenses = (
        sorted(p.name for p in root.iterdir() if p.is_file() and p.name.upper().startswith("LICENSE"))
        if root.is_dir()
        else []
    )
    revision = git_revision(root)
    all_entries: list[dict] = []
    for path in files:
        all_entries.extend(index_file(path, root))

    matched: list[dict] = []
    test_files = list(files)
    if root.is_file():
        sibling_tests = root.parent / "tests"
        if sibling_tests.is_dir():
            test_files.extend(_iter_py_files(sibling_tests))
    test_base = root.parent if root.is_file() else root

    if symbols:
        init_by_class = {
            (e["file"], e["qualname"][:-9]): e
            for e in all_entries
            if e["kind"] == "method" and e["name"] == "__init__"
        }
        for sym in symbols:
            if "." in sym:
                hits = [e for e in all_entries if e["qualname"] == sym]
            else:
                hits = [e for e in all_entries if e["name"] == sym or e["qualname"] == sym]
            # Prefer non-test definitions first.
            hits.sort(key=lambda e: (_is_test_path(e["file"]), e["file"], e["start"]))
            expanded: list[dict] = []
            seen: set[tuple[str, int, str]] = set()
            for h in hits[:12]:
                key = (h["file"], h["start"], h["qualname"])
                if key not in seen:
                    seen.add(key)
                    expanded.append(h)
                if h["kind"] == "class":
                    ctor = init_by_class.get((h["file"], h["qualname"]))
                    if ctor:
                        ckey = (ctor["file"], ctor["start"], ctor["qualname"])
                        if ckey not in seen:
                            seen.add(ckey)
                            expanded.append(ctor)
            matched.append(
                {
                    "query": sym,
                    "definitions": expanded,
                    "tests": find_tests(test_files, test_base, sym, limit=max_tests),
                }
            )
    else:
        non_test = [e for e in all_entries if not _is_test_path(e["file"]) and e["kind"] != "method"]
        matched.append({"query": "*", "definitions": non_test[:40], "tests": []})

    return {
        "root": str(root),
        "revision": revision,
        "version": version,
        "licenses": licenses,
        "py_files": len(files),
        "results": matched,
    }


def _print_report(report: dict) -> None:
    meta = [f"root={report['root']}", f"py_files={report['py_files']}"]
    if report["revision"]:
        meta.append(f"git={report['revision']}")
    if report["version"]:
        meta.append(f"version={report['version']}")
    if report["licenses"]:
        meta.append(f"licenses={','.join(report['licenses'])}")
    print("== Scout: " + " | ".join(meta))
    for group in report["results"]:
        print(f"\n[{group['query']}]")
        if not group["definitions"]:
            print("  (no definition found)")
        for d in group["definitions"]:
            sig = d["signature"]
            print(f"  {d['file']}:{d['start']}-{d['end']}  {d['kind']} {d['qualname']}{sig}")
        if group["tests"]:
            print("  tests: " + ", ".join(group["tests"]))


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("path", nargs="?", type=Path, help="local repository directory or .py file")
    src.add_argument("--module", help="installed Python package/module name (e.g. sklearn.preprocessing._data)")
    cli.add_argument(
        "--symbol",
        action="append",
        default=[],
        help="function, class, or Class.method name to inspect (repeatable)",
    )
    cli.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = cli.parse_args()
    try:
        if args.module:
            root, version = resolve_module_root(args.module)
        else:
            root, version = args.path.resolve(), ""
            if not root.exists():
                raise ValueError(f"path not found: {root}")
        report = scout(root, args.symbol or None, version=version)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

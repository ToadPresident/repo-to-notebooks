#!/usr/bin/env python3
"""Verify trusted notebooks in fresh kernels. Optionally package only the verified bytes."""

from __future__ import annotations

import argparse
import base64
import glob
import os
import re
import sys
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath

import nbformat

if __package__:
    from .audit_notebook import audit_book
    from .check_sources import check_sources
    from .claims import check_claims
    from .notebook_checks import (
        check_pair,
        compare_outputs,
        execute_clean,
        timing_pattern,
        verify_exercises,
    )
    from .scout import resolve_module_root
else:
    from audit_notebook import audit_book
    from check_sources import check_sources
    from claims import check_claims
    from notebook_checks import (
        check_pair,
        compare_outputs,
        execute_clean,
        timing_pattern,
        verify_exercises,
    )
    from scout import resolve_module_root


def snapshot(root, files, manifest=None):
    """Read the complete input set before starting any kernel."""
    root = root.absolute()
    wanted = {}
    if manifest:
        if files:
            raise ValueError("use either a manifest or a fresh list of files")
        for line in manifest.read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
            if not match or match[2] in wanted:
                raise ValueError(f"invalid or duplicate checksum entry: {line!r}")
            wanted[match[2]] = match[1]
        files = [root / name for name in wanted]
    entries = {}
    seen = {"sha256sums"}
    for path in files:
        path = Path(path)
        name = path.absolute().relative_to(root).as_posix()
        if (
            not path.resolve().is_relative_to(root.resolve())
            or ".." in PurePosixPath(name).parts
            or PureWindowsPath(name).drive
            or "\\" in name
            or "\n" in name
            or "\r" in name
            or name.casefold() in seen
            or name.lower().endswith(".zip")
        ):
            raise ValueError(f"unsafe, duplicate or reserved entry: {name!r}")
        seen.add(name.casefold())
        data = path.read_bytes()
        if manifest and sha256(data).hexdigest() != wanted.get(name):
            raise ValueError(f"checksum mismatch: {name}")
        entries[name] = data
    if not any(name.lower().endswith(".ipynb") for name in entries):
        raise ValueError("no notebooks selected")
    return entries


def _write_bundle(entries, dest):
    """Publish a new ZIP atomically, never replace an accepted bundle."""
    sums = "".join(
        f"{sha256(raw).hexdigest()}  {name}\n" for name, raw in sorted(entries.items())
    )
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "verified.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for name, raw in entries.items():
                z.writestr(name, raw)
            z.writestr("SHA256SUMS", sums)
        with zipfile.ZipFile(archive) as z:
            if z.read("SHA256SUMS") != sums.encode() or any(
                z.read(k) != v for k, v in entries.items()
            ):
                raise ValueError("archive readback failed")
        try:
            os.link(archive, dest)
        except OSError:
            # Fallback for filesystems without hard links; still never overwrite.
            with dest.open("xb") as f:
                f.write(archive.read_bytes())


def _dump_images(book, name: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    count = 0
    for idx, cell in enumerate(book.cells):
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            for mime, ext in (("image/png", "png"), ("image/jpeg", "jpg")):
                if mime in data and data[mime]:
                    count += 1
                    dest = out_dir / f"{stem}_cell{idx}_{count}.{ext}"
                    dest.write_bytes(base64.b64decode(data[mime]))
    return count


def verify(
    entries,
    *,
    bundle=None,
    timeout=600,
    cold=False,
    timing=None,
    strict_images=False,
    require_claims=False,
    allow_unbound=False,
    normalize_volatile=True,
    dump_images=None,
    require_exercises=False,
    source_root=None,
    require_sources=False,
    declared_deps=None,
):
    if bundle and bundle.exists():
        raise FileExistsError(f"refusing to replace {bundle}")
    books = {}
    for name, raw in entries.items():
        if name.lower().endswith(".ipynb"):
            book = nbformat.reads(raw.decode("utf-8"), as_version=4)
            if not audit_book(book, name, declared_deps=declared_deps):
                raise ValueError(
                    f"{name}: static FAIL | replay NOT RUN | comparison NOT RUN"
                )
            books[name] = book
    if not books:
        raise ValueError("no notebooks selected")
    for name, book in books.items():
        if name.endswith(".zh.ipynb"):
            other = name[: -len(".zh.ipynb")] + ".en.ipynb"
            if other in books:
                check_pair(book, books[other])
                print(f"{name}: bilingual code PASS")
    for name, book in books.items():
        try:
            fresh = execute_clean(book, timeout=timeout, cold=cold)
            if not audit_book(fresh, name + " (replayed)"):
                raise ValueError("replayed output failed audit")
        except Exception as exc:
            raise ValueError(
                f"{name}: replay FAIL | comparison NOT RUN\n{str(exc)[-1200:]}"
            ) from exc
        try:
            compare_outputs(
                book,
                fresh,
                timing=timing,
                strict_images=strict_images or bool(bundle),
                normalize_volatile=normalize_volatile,
            )
            required = require_claims or (bool(bundle) and not allow_unbound)
            bound = check_claims(fresh, required=required)
            if bound:
                print(f"{name}: {len(bound)} bound Markdown cell(s) PASS")
            else:
                print(
                    f"{name}: unbound Markdown NOT CHECKED (execution and outputs only)"
                )
        except ValueError as exc:
            raise ValueError(f"{name}: replay PASS | comparison FAIL | {exc}") from exc
        tested = verify_exercises(
            book, timeout=timeout, cold=False, required=require_exercises
        )
        if tested:
            total_muts = sum(n for _, n in tested)
            print(
                f"{name}: {len(tested)} exercise cell(s) ({total_muts} parameter mutation(s)) PASS"
            )
        if source_root is not None:
            src_problems, src_verified = check_sources(book, Path(source_root))
            if src_problems:
                raise ValueError(
                    f"{name}: source citation FAIL | " + "; ".join(src_problems)
                )
            if src_verified:
                print(f"{name}: {len(src_verified)} source citation(s) PASS")
            else:
                if require_sources:
                    raise ValueError(
                        f"{name}: source citation FAIL | 0 explicit .py citations found (--require-sources)"
                    )
                print(f"{name}: 0 explicit .py citations found — NOT CHECKED")
        elif require_sources:
            raise ValueError("--require-sources requires --repo or --module")
        if dump_images is not None:
            n_img = _dump_images(fresh, name, Path(dump_images))
            print(f"{name}: dumped {n_img} image(s) to {dump_images}")
        print(f"{name}: replay PASS | comparison PASS", flush=True)
    if bundle:
        _write_bundle(entries, bundle)
        print(f"Bundled {len(entries)} checked files: {bundle}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "files", nargs="*", type=Path, help="notebooks and explicit companion files"
    )
    cli.add_argument(
        "--root",
        type=Path,
        help="archive root (default: manifest directory or common parent)",
    )
    cli.add_argument(
        "--manifest", type=Path, help="existing SHA256SUMS, checked before execution"
    )
    cli.add_argument(
        "--bundle", type=Path, help="new ZIP path, never overwritten (strict images)"
    )
    cli.add_argument(
        "--timeout", type=int, default=600, help="positive per-cell seconds"
    )
    cli.add_argument(
        "--cold", action="store_true", help="fresh Matplotlib cache per notebook"
    )
    cli.add_argument(
        "--strict-images", action="store_true", help="also compare PNG/JPEG bytes"
    )
    cli.add_argument(
        "--timing-line", help="one exact stdout line template containing {seconds}"
    )
    cli.add_argument(
        "--exact-volatile",
        action="store_true",
        help="do not normalize dynamic HTML table IDs, DOM UUIDs, or object memory addresses",
    )
    cli.add_argument(
        "--dump-images",
        type=Path,
        help="extract verified PNG/JPEG outputs into this directory for visual inspection",
    )
    cli.add_argument(
        "--require-exercises",
        action="store_true",
        help="require at least one mutation-tested exercise cell",
    )
    src_group = cli.add_mutually_exclusive_group()
    src_group.add_argument(
        "--repo",
        type=Path,
        help="verify explicit .py source citations in Markdown against this repository",
    )
    src_group.add_argument(
        "--module",
        help="verify explicit .py source citations in Markdown against an installed Python module",
    )
    cli.add_argument(
        "--require-sources",
        action="store_true",
        help="fail if --repo/--module finds zero verifiable .py citations",
    )
    cli.add_argument(
        "--declared-deps",
        help="comma-separated required third-party packages to cross-check against actual AST imports",
    )
    prose = cli.add_mutually_exclusive_group()
    prose.add_argument(
        "--require-claims",
        action="store_true",
        help="require bound Markdown even without a ZIP",
    )
    prose.add_argument(
        "--allow-unbound",
        action="store_true",
        help="allow a legacy unbound notebook in a new ZIP",
    )
    args = cli.parse_args()
    if not args.files and not args.manifest:
        cli.error("supply files or --manifest")
    if args.timeout <= 0:
        cli.error("--timeout must be positive")
    try:
        expanded = []
        for p in args.files:
            raw = str(p)
            matches = sorted(glob.glob(raw)) if glob.has_magic(raw) else []
            expanded.extend(Path(m) for m in matches) if matches else expanded.append(p)
        files = expanded
        root = args.root or (
            args.manifest.parent
            if args.manifest
            else Path(os.path.commonpath([p.absolute().parent for p in files]))
        )
        entries = snapshot(root, files, args.manifest)
        timing = timing_pattern(args.timing_line) if args.timing_line else None
        if timing:
            print("Variable elapsed time only:", args.timing_line)
        print(
            "PNG/JPEG comparison:",
            "exact" if args.strict_images or args.bundle else "presence and type",
        )
        source_root = None
        if args.repo:
            source_root = args.repo.resolve()
            if not source_root.exists():
                raise ValueError(f"repo path not found: {source_root}")
        elif args.module:
            source_root, _ = resolve_module_root(args.module)
        declared = (
            [s.strip() for s in args.declared_deps.split(",") if s.strip()]
            if args.declared_deps is not None
            else None
        )
        verify(
            entries,
            bundle=args.bundle,
            cold=args.cold,
            timeout=args.timeout,
            timing=timing,
            strict_images=args.strict_images,
            require_claims=args.require_claims,
            allow_unbound=args.allow_unbound,
            normalize_volatile=not args.exact_volatile,
            dump_images=args.dump_images,
            require_exercises=args.require_exercises,
            source_root=source_root,
            require_sources=args.require_sources,
            declared_deps=declared,
        )
    except (
        OSError,
        ValueError,
        SyntaxError,
        TypeError,
        nbformat.ValidationError,
    ) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

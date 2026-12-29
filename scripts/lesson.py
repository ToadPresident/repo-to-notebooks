#!/usr/bin/env python3
"""Create a starter builder, or execute a trusted builder (.py) / notebook (.ipynb)."""

import argparse
import runpy
import sys
from pathlib import Path

import nbformat as nb

if __package__:
    from .claims import render_claims
    from .notebook_checks import execute_clean
else:
    from claims import render_claims
    from notebook_checks import execute_clean


def _has_claims(book) -> bool:
    if book.metadata.get("r2n_claims") is not None:
        return True
    return any(
        c.metadata.get("r2n", {}).get("role") in ("claim", "evidence")
        for c in book.cells
    )


def build(cells, *, cold=False, require_claims=False):
    kernel = {"name": "python3", "language": "python", "display_name": "Python 3"}
    book = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})
    executed = execute_clean(book, cold=cold)
    if require_claims or _has_claims(executed):
        render_claims(executed)
    nb.validate(executed)
    return executed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "builder",
        type=Path,
        help="Python file defining `cells`, or an existing .ipynb to execute cleanly",
    )
    parser.add_argument(
        "--init", action="store_true", help="write a starter builder and stop"
    )
    parser.add_argument(
        "--out", type=Path, help="output .ipynb (default: next to builder)"
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="overwrite an existing output .ipynb when iterating",
    )
    parser.add_argument(
        "--warm",
        action="store_true",
        help="reuse local Matplotlib cache for faster iteration",
    )
    parser.add_argument(
        "--require-claims",
        action="store_true",
        help="require claim/evidence computed Markdown cells",
    )
    args = parser.parse_args()
    if args.init:
        if args.out:
            parser.error("use --out when executing the builder, after --init")
        template = Path(__file__).resolve().parents[1] / "assets" / "lesson.py"
        mode = "wb" if args.force else "xb"
        with args.builder.open(mode) as f:
            f.write(template.read_bytes())
        print(f"Edit {args.builder} and then run this command without --init.")
        return
    out = args.out or args.builder.with_suffix(".ipynb")
    if out.suffix != ".ipynb" or (out.exists() and not args.force):
        parser.error(f"choose a new .ipynb path or pass --force: {out}")
    cold = not args.warm
    if args.builder.suffix == ".ipynb":
        book = nb.read(args.builder, as_version=4)
        doc = execute_clean(book, cold=cold)
        if args.require_claims or _has_claims(doc):
            render_claims(doc)
        nb.validate(doc)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        lesson = runpy.run_path(str(args.builder))
        doc = build(
            lesson["cells"], cold=cold, require_claims=args.require_claims
        )
    mode = "w" if args.force else "x"
    with out.open(mode, encoding="utf-8") as f:
        nb.write(doc, f)
    flag = " --require-claims" if _has_claims(doc) else ""
    print(f"Built {out}. Verify with: verify_notebooks.py --cold{flag} {out}")


if __name__ == "__main__":
    main()

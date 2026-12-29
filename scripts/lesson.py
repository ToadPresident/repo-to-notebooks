#!/usr/bin/env python3
"""Create a small editable builder or execute a trusted one. Never overwrite a lesson."""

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


def build(cells, *, cold=False):
    kernel = {"name": "python3", "language": "python", "display_name": "Python 3"}
    book = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})
    executed = execute_clean(book, cold=cold)
    render_claims(executed)
    nb.validate(executed)
    return executed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "builder", type=Path, help="Python file defining a list named cells"
    )
    parser.add_argument(
        "--init", action="store_true", help="write a starter builder and stop"
    )
    parser.add_argument(
        "--out", type=Path, help="new .ipynb (default: next to builder)"
    )
    args = parser.parse_args()
    if args.init:
        if args.out:
            parser.error("use --out when executing the builder, after --init")
        template = Path(__file__).resolve().parents[1] / "assets" / "lesson.py"
        with args.builder.open("xb") as f:
            f.write(template.read_bytes())
        print(f"Edit {args.builder} and then run this command without --init.")
        return
    out = args.out or args.builder.with_suffix(".ipynb")
    if out.suffix != ".ipynb" or out.exists():
        parser.error(f"choose a new .ipynb path: {out}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    lesson = runpy.run_path(str(args.builder))
    doc = build(lesson["cells"], cold=True)
    with out.open("x", encoding="utf-8") as f:
        nb.write(doc, f)
    print(
        f"Built {out}. Replay it with verify_notebooks.py --require-claims before sharing."
    )


if __name__ == "__main__":
    main()

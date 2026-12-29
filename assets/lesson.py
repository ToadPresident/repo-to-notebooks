"""Starter for scripts/lesson.py. Replace the toy example with your source and data."""

from claims import claim, evidence, exercise
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md

cells = [
    claim(
        "# What changes when duplicates count once?\n\n"
        "There are {total} observations and {unique} distinct values "
        "({unique:vs:total} the observation count)."
    ),
    md(
        "Python 3, standard library. Count observations first, then count the set of values."
    ),
    code(
        "xs = [3, 3, 5, 7]\ncounts = (len(xs), len(set(xs)))\n"
        "assert counts == (4, 3)\nprint(counts)"
    ),
    evidence("dict(total=counts[0], unique=counts[1])"),
    claim(
        "| Measure | Count |\n|---|---:|\n| All | {total} |\n| Distinct | {unique} |"
    ),
    md(
        "## Try it\n\n"
        "A set keeps one copy of each value. Change `extra` below from `5` (duplicate) "
        "to `9` (new value) and re-run to verify the invariant."
    ),
    exercise(
        "extra = 5\n"
        "ys = xs + [extra]\n"
        "expected_unique = len(set(xs)) + int(extra not in xs)\n"
        "assert len(ys) == len(xs) + 1 and len(set(ys)) == expected_unique\n"
        "print(f'extra={extra}: total={len(ys)}, distinct={len(set(ys))}')",
        try_values=[{"extra": 9}, {"extra": 3}],
    ),
]

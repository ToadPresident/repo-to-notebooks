"""Starter for scripts/lesson.py. Replace the toy example with your source and data."""

from claims import claim, evidence
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md

cells = [
    claim(
        "# What changes when duplicates count once?\n\n"
        "There are {total} observations and {unique} distinct values."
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
    md("A set keeps one copy of each value. What happens if we append another 5?"),
    code(
        "ys = xs + [5]\nassert len(ys) > len(xs) and set(ys) == set(xs)\nprint(len(ys), len(set(ys)))"
    ),
]

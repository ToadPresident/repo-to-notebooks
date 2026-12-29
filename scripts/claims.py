"""Render selected Markdown from one executed result cell. No expression evaluation."""

from __future__ import annotations

import math
import re
from string import Formatter

import nbformat as nb

WORDS = {
    "en": ("less than", "equal to", "greater than"),
    "zh": ("低于", "等于", "高于"),
}


def claim(template, *, lang="en"):
    """Use as the opening cell, and for any other result paragraphs or tables."""
    return nb.v4.new_markdown_cell(
        metadata={"r2n": {"role": "claim", "template": template, "lang": lang}}
    )


def exercise(source, *, try_values):
    """Mark an interactive reader exercise cell with parameter edits that must stay green."""
    if not isinstance(try_values, list) or not try_values:
        raise ValueError("exercise requires a nonempty list of parameter-override dicts")
    for spec in try_values:
        if not isinstance(spec, dict) or not spec:
            raise ValueError("each try_values entry must be a nonempty dict")
        for key in spec:
            if not isinstance(key, str) or not key.isidentifier():
                raise ValueError(f"invalid exercise parameter name: {key!r}")
    return nb.v4.new_code_cell(
        source,
        metadata={"r2n": {"role": "exercise", "try": try_values}},
    )


def evidence(expression):
    """Make a self-contained cell that publishes named JSON scalars computed in the lesson."""
    return nb.v4.new_code_cell(
        "import json as _json\nfrom IPython.display import display as _display\n"
        f"_facts = (\n{expression}\n)\n"
        "_text = _json.dumps(_facts, ensure_ascii=False, allow_nan=False, sort_keys=True)\n"
        "_display({'application/json': _json.loads(_text), 'text/plain': _text}, raw=True)",
        metadata={"r2n": {"role": "evidence"}},
    )


def _values(cell):
    data = [o.get("data", {}) for o in cell.get("outputs", [])]
    items = [d["application/json"] for d in data if "application/json" in d]
    if len(items) != 1 or not isinstance(items[0], dict) or not items[0]:
        raise ValueError("expected one nonempty evidence dictionary")
    for key, value in items[0].items():
        if not key.isidentifier() or type(value) not in (int, float, str, bool):
            raise ValueError(f"expected a named JSON scalar for {key!r}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite evidence: {key}")
    return items[0]


def _render(meta, values):
    """Allow simple identifiers, bounded numeric precision and a two-field comparison."""
    lang, template = meta.get("lang"), meta.get("template")
    if lang not in WORDS or not isinstance(template, str):
        raise ValueError("expected a template and a supported language")
    parts, fields = [], []
    for text, name, spec, conversion in Formatter().parse(template):
        parts.append(text)
        if name is None:
            continue
        if name not in values or conversion is not None:
            raise ValueError(f"invalid evidence field {name!r}")
        fields.append((name, spec))
        value = values[name]
        if spec.startswith("vs:"):
            other = values.get(spec[3:])
            if type(value) not in (int, float) or type(other) not in (int, float):
                raise ValueError("comparison requires two numeric fields")
            parts.append(WORDS[lang][1 + (value > other) - (value < other)])
        elif not spec or re.fullmatch(r"\.\d{1,2}[fg%]", spec):
            parts.append(format(value, spec))
        else:
            raise ValueError(f"unsupported fact format: {spec!r}")
    if not fields:
        raise ValueError("a claim needs at least one evidence field")
    return "".join(parts), sorted(fields)


def _parts(book):
    claims, results = [], []
    for i, cell in enumerate(book.cells):
        role = cell.metadata.get("r2n", {}).get("role")
        if role == "claim":
            if cell.cell_type != "markdown":
                raise ValueError(f"expected Markdown claim at cell [{i}]")
            claims.append(i)
        elif role == "evidence":
            if cell.cell_type != "code":
                raise ValueError(f"expected executable evidence at cell [{i}]")
            results.append(i)
    return claims, results


def _process(book, *, build=False, required=False):
    claims, results = _parts(book)
    registered = book.metadata.get("r2n_claims")
    if not (claims or results or registered is not None or required):
        return []
    if not claims or claims[0] != 0 or len(results) != 1:
        raise ValueError(
            "need a bound opening Markdown cell and exactly one evidence cell"
        )
    layout = {"markdown": claims, "evidence": results[0]}
    if not build and layout != registered:
        raise ValueError("bound cell layout changed or missing")
    values = _values(book.cells[results[0]])
    signatures = []
    for i in claims:
        cell = book.cells[i]
        text, fields = _render(cell.metadata.r2n, values)
        if build:
            cell.source = text
        elif cell.source != text:
            pos = next(
                (j for j, (a, b) in enumerate(zip(cell.source, text)) if a != b),
                min(len(cell.source), len(text)),
            )
            span = slice(max(pos - 18, 0), pos + 32)
            raise ValueError(
                f"cell [{i}] bound Markdown differs: saved {cell.source[span]!r} / "
                f"computed {text[span]!r}"
            )
        signatures.append((i, fields))
    if build:
        book.metadata["r2n_claims"] = layout
    return signatures


def render_claims(executed):
    """Builder only. Keep verification read-only."""
    _process(executed, build=True, required=True)
    return executed


def check_claims(book, *, required=False):
    return _process(book, required=required)


def check_claim_pair(zh, en):
    left, right = check_claims(zh), check_claims(en)
    if left != right:
        raise ValueError("bilingual claims reference different fields or formats")
    for i, _ in left:
        if (zh.cells[i].metadata.r2n.lang, en.cells[i].metadata.r2n.lang) != (
            "zh",
            "en",
        ):
            raise ValueError(f"cell [{i}] wrong claim language")

"""Shared builder utilities for the toyreg notebook suite.

All builders:
  - verify the frozen manifest before reading anything;
  - extract repo function slices verbatim (AST-based line ranges);
  - embed data as data-only payloads with SHA-256 checks;
  - assert build-time recomputations equal frozen results;
  - execute cells with nbclient and save complete outputs;
  - fail on execution errors, missing execution counts, or font warnings.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import html
import json
import math
import re
import sys
from decimal import Decimal
import zlib
from pathlib import Path

import nbformat as nbf
import numpy as np
from nbclient import NotebookClient

BUILDERS_DIR = Path(__file__).resolve().parent
EXAMPLES = BUILDERS_DIR.parent
ROOT = EXAMPLES.parent
TOYREPO = EXAMPLES / "toyrepo"
TOYREG = TOYREPO / "toyreg"
FROZEN_DIR = TOYREPO / "experiments"
NB_DIR = EXAMPLES / "notebooks"
PLOT_STYLE_PATH = ROOT / "assets" / "plot_style.py"
COLAB_BADGE = "https://colab.research.google.com/assets/colab-badge.svg"
COLAB_BASE = (
    "https://colab.research.google.com/"
    + "github/"
    + "Toad" + "President"
    + "/repo-to-notebooks/blob/main/examples/notebooks/"
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.notebook_checks import font_notice  # noqa: E402

if str(TOYREPO) not in sys.path:
    sys.path.insert(0, str(TOYREPO))

KERNEL_METADATA = {
    "kernelspec": {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    },
    "language_info": {"name": "python"},
}


# ---------------------------------------------------------------------------
# Files, hashing, frozen data
# ---------------------------------------------------------------------------

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def assert_same_shape(actual, expected, label="sequence"):
    """Assert equal length/shape before any elementwise comparison."""
    if hasattr(actual, "shape") and hasattr(expected, "shape"):
        assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    else:
        assert len(actual) == len(expected), (label, len(actual), len(expected))
    return actual


def assert_close_sequence(actual, expected, *, atol=1e-12, rtol=0.0,
                          label="sequence"):
    """Assert equal shape/length, then compare elements with numeric tolerance."""
    assert_same_shape(actual, expected, label)
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert abs(float(a) - float(e)) <= atol + rtol * abs(float(e)), (
            label, i, a, e)
    return actual


def assert_equal_sequence(actual, expected, label="sequence"):
    """Assert equal shape/length, then compare elements exactly."""
    assert_same_shape(actual, expected, label)
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (label, i, a, e)
    return actual


def colab_badge(filename: str) -> str:
    return f"[![Open In Colab]({COLAB_BADGE})]({COLAB_BASE}{filename})"


def load_frozen() -> dict:
    """Verify hashes and load frozen results/signal/manifest."""
    manifest_path = FROZEN_DIR / "frozen_manifest.json"
    results_path = FROZEN_DIR / "frozen_results.json"
    npz_path = FROZEN_DIR / "frozen_signal.npz"
    manifest = json.loads(read_text(manifest_path))
    for rel_path, expected in manifest["files"].items():
        path = EXAMPLES / rel_path
        assert path.exists(), f"manifest file missing: {rel_path}"
        actual = sha256_file(path)
        assert actual == expected, (
            f"manifest hash mismatch for {rel_path}: {actual} != {expected}")
    results_bytes = results_path.read_bytes()
    results = json.loads(results_bytes.decode("utf-8"))
    assert results["signal_npz_sha256"] == manifest["files"][
        "toyrepo/experiments/frozen_signal.npz"]
    assert results["schema"] == "toyreg-frozen-v1"
    with np.load(npz_path, allow_pickle=False) as npz:
        noisy = npz["noisy"].copy()
        clean = npz["clean"].copy()
    assert noisy.shape == (12000,) and clean.shape == (12000,)
    return {
        "manifest": manifest,
        "results": results,
        "results_sha256": sha256_bytes(results_bytes),
        "npz_sha256": manifest["files"][
            "toyrepo/experiments/frozen_signal.npz"],
        "npz_bytes": npz_path.read_bytes(),
        "noisy": noisy,
        "clean": clean,
        "toyrepo_dir": TOYREPO,
        "frozen_dir": FROZEN_DIR,
    }




# ---------------------------------------------------------------------------
# Rendered markdown table verification (verified-value registry)
# ---------------------------------------------------------------------------

_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?>([-+]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][-+]?\d+)?))"
    r"(?:\s*(ms|khz|hz|db|s|%|％|‰|‱|ppm|ppb|ppt|pct|percent|per\s*cent))?"
    r"(?=$|[^A-Za-z0-9_.。]|[.。](?![A-Za-z0-9_]))",
    re.IGNORECASE,
)
_ARRAY_UNIT_RE = re.compile(
    r"\[(?P<body>[^\]]*)\](?:`?)\s*"
    r"(ms|khz|hz|db|s|%|％|‰|‱|ppm|ppb|ppt|pct|percent)"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_TABLE_CAPTION_RE = re.compile(r"\*\*((?:Table|表)\s+[A-Z0-9.]+)\.\*\*")
_NUM_TAIL_TERMINATORS = frozenset(";,)]}|`([{}（）【），；、）】》」』")
_NUM_SENTENCE_TERMINATORS = frozenset(".。!?！？")


def _numeric_tail_suffix(cleaned: str, match: re.Match) -> str:
    """Return a non-terminator suffix after the numeric core, or ``""``.

    Bound empty-unit positions must reject any suffix after the numeric core
    without relying on an enumerated unit list: adjacent or space-separated
    letters/CJK/unit words such as ``bps``, ``bp``, ``basis points``, ``万``,
    or ``per cent`` are invalid. Legal endings are end-of-string, trailing
    whitespace, sentence punctuation followed by a non-word character/end, and
    structural delimiters (comma/semicolon/brackets/table pipe/backticks).
    The returned text is the offending suffix up to the next legal boundary.
    """
    rest = cleaned[match.end(1):]
    stripped = rest.lstrip()
    if not stripped:
        return ""
    first = stripped[0]
    if first in _NUM_TAIL_TERMINATORS:
        return ""
    if first in _NUM_SENTENCE_TERMINATORS:
        if len(stripped) == 1 or not (stripped[1].isalnum()
                                      or stripped[1] == "_"):
            return ""
    end = 1
    while end < len(stripped):
        ch = stripped[end]
        if ch in _NUM_TAIL_TERMINATORS or ch in _NUM_SENTENCE_TERMINATORS:
            break
        end += 1
    return stripped[:end].strip()


def _unit_token_after_core(cleaned: str, match: re.Match) -> str:
    """Return the full unit token after a numeric core for explicit units.

    The token ends at whitespace, a structural delimiter, sentence punctuation
    followed by a non-word character/end, or end-of-string. Continuation
    characters such as ``/sample`` or ``/Hz`` stay attached to the unit token,
    so a bound unit such as ``s`` or ``dB`` no longer matches a suffixed form.
    """
    rest = cleaned[match.end(1):]
    stripped = rest.lstrip()
    if not stripped:
        return ""
    if stripped[0] in _NUM_TAIL_TERMINATORS:
        return ""
    if stripped[0] in _NUM_SENTENCE_TERMINATORS:
        if len(stripped) == 1 or not (stripped[1].isalnum()
                                      or stripped[1] == "_"):
            return ""
    end = 0
    while end < len(stripped):
        ch = stripped[end]
        if ch.isspace() or ch in _NUM_TAIL_TERMINATORS:
            break
        if ch in _NUM_SENTENCE_TERMINATORS:
            if (end + 1 < len(stripped)
                    and (stripped[end + 1].isalnum()
                         or stripped[end + 1] == "_")):
                end += 1
                continue
            break
        end += 1
    return stripped[:end].strip()


def _unit_right_suffix(cleaned: str, pos: int) -> str:
    """Return a non-terminator continuation immediately after a unit token."""
    rest = cleaned[pos:]
    if not rest:
        return ""
    first = rest[0]
    if first.isspace() or first in _NUM_TAIL_TERMINATORS:
        return ""
    if first in _NUM_SENTENCE_TERMINATORS:
        if len(rest) == 1 or not (rest[1].isalnum() or rest[1] == "_"):
            return ""
    end = 1
    while end < len(rest):
        ch = rest[end]
        if ch.isspace() or ch in _NUM_TAIL_TERMINATORS:
            break
        if ch in _NUM_SENTENCE_TERMINATORS:
            if (end + 1 < len(rest)
                    and (rest[end + 1].isalnum()
                         or rest[end + 1] == "_")):
                end += 1
                continue
            break
        end += 1
    return rest[:end].strip()


def _parse_numbered_tables(texts: list[str]) -> dict[str, dict]:
    """Parse numbered markdown tables, preserving header and separator rows.

    Each returned entry is ``{"header": [...], "separator": [...], "rows":
    [[...], ...]}``. The header, separator, and every data row must all have
    the same number of cells, and the separator must consist of valid markdown
    alignment cells.
    """
    tables: dict[str, dict] = {}
    for text in texts:
        lines = text.splitlines()
        pending = None
        i = 0
        while i < len(lines):
            line = lines[i]
            m = _TABLE_CAPTION_RE.search(line)
            if m:
                cap = m.group(1).strip()
                if cap.startswith("表 "):
                    cap = "Table " + cap[2:]
                pending = cap
            if line.lstrip().startswith("|"):
                j = i
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    j += 1
                block = lines[i:j]
                if pending is not None:
                    assert pending not in tables, f"duplicate numbered table: {pending}"
                    row_cells = []
                    for ln in block:
                        stripped_line = ln.strip()
                        assert (stripped_line.startswith("|")
                                and stripped_line.endswith("|")), (
                            f"malformed table row (missing outer pipe) in "
                            f"{pending}: {ln!r}")
                        # Remove exactly one outer pipe per side; any additional
                        # leading/trailing pipe denotes an empty cell and must
                        # participate in the column-count checks below.
                        row_cells.append([
                            c.strip() for c in stripped_line[1:-1].split("|")
                        ])
                    assert len(row_cells) >= 2, f"malformed table {pending}"
                    header = row_cells[0]
                    sep = row_cells[1]
                    rows = row_cells[2:]
                    ncols = len(header)
                    assert ncols >= 1 and all(
                        c != "" for c in header
                    ), f"malformed header in {pending}: {header}"
                    assert len(sep) == ncols, (
                        f"separator column count mismatch in {pending}: "
                        f"{len(sep)} vs header {ncols}")
                    assert sep and all(
                        re.fullmatch(r":?-{2,}:?", c.replace(" ", ""))
                        for c in sep
                    ), f"malformed separator in {pending}: {sep}"
                    for ridx, row in enumerate(rows, start=3):
                        assert len(row) == ncols, (
                            f"inconsistent column count in {pending} table row "
                            f"{ridx}: {len(row)} vs header {ncols}")
                    tables[pending] = {
                        "header": header,
                        "separator": sep,
                        "rows": rows,
                    }
                    pending = None
                i = j
                continue
            i += 1
    return tables


def _normalize_numeric_cell(cell: str) -> str:
    """Normalise a rendered markdown data cell before numeric extraction.

    HTML entities are decoded (e.g. ``&minus;`` -> U+2212), Unicode minus
    variants U+2212/U+FF0D are mapped to ASCII ``-`` (en-dash U+2013 is not a
    sign), bold/italic emphasis markers are removed so a sign separated from
    its digits by ``*``/``**``/``_``/``__`` becomes adjacent, and SHA-256 /
    backticked hex provenance tokens are blanked out.
    """
    cleaned = html.unescape(cell)
    cleaned = cleaned.replace("\u2212", "-").replace("\uff0d", "-")
    cleaned = cleaned.replace("*", "")
    cleaned = re.sub(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])", "", cleaned)
    cleaned = re.sub(r"SHA-?256", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"`[0-9a-fA-F]{8,}`", " ", cleaned)
    return cleaned


class VerifiedValueRegistry:
    """Registry of verified values bound to rendered markdown table cells.

    Values are bound by ``(table_id, row_key, column_index, numeric_position)``.
    The rendered numbered table must contain exactly the bound header sequence
    and row keys (no missing/extra/duplicate rows), the bound column count,
    consistent header/separator/data column counts, and for every cell exactly
    the bound numeric tokens in order. Cells listed in ``exact_cols`` hold
    contract constants and are compared by exact canonical decimal equality;
    ``exact_positions`` optionally assigns a decimal precision (e.g. ``6`` for
    six-decimal threshold displays) to individual ``(column, numeric_position)``
    entries, with the bind-time tolerance stored in the registry metadata.
    Computed values retain display-precision tolerance. Unicode minus signs (U+2212 and the
    fullwidth U+FF0D) are normalised to ASCII ``-`` before numeric extraction;
    en-dash (U+2013) is not treated as a sign. Unit suffixes directly adjacent
    to a number (e.g. ``0.75s``) are recognised; hex hash tokens and SHA-256
    identifiers are excluded.
    """

    def __init__(self, required_tables: list[str]):
        self.required_tables = list(required_tables)
        self._rows: dict[str, dict[str, list[list[float]]]] = {
            t: {} for t in self.required_tables}
        self._headers: dict[str, list[str]] = {}
        self._exact: dict[str, dict[str, dict[tuple[int, int], tuple]]] = {
            t: {} for t in self.required_tables}
        self._units: dict[str, dict[str, dict[tuple[int, int], str]]] = {
            t: {} for t in self.required_tables}
        self._ncols: dict[str, int] = {}

    @staticmethod
    def _canonical(text: str) -> str:
        return re.sub(r"[\W_]+", "", text.casefold())

    @staticmethod
    def _normalize_header(text: str) -> str:
        return " ".join(str(text).split())

    def bind_header(self, table: str, header_cells: list[str]) -> None:
        assert table in self._rows, f"table not registered: {table}"
        assert table not in self._headers, f"duplicate header binding: {table}"
        assert header_cells, f"empty header binding for {table}"
        self._headers[table] = [
            self._normalize_header(cell) for cell in header_cells
        ]

    def bind_row(self, table: str, row_key: str, cells: list, *,
                 exact_cols=(), exact_positions=None,
                 unit_positions=None) -> None:
        assert table in self._rows, f"table not registered: {table}"
        key = self._canonical(row_key)
        assert key, f"empty row key for {table}"
        assert key not in self._rows[table], (
            f"duplicate row binding {key!r} in {table}")
        ncols = len(cells)
        if table in self._ncols:
            assert self._ncols[table] == ncols, (
                f"column-count mismatch while binding {table}: {ncols} vs {self._ncols[table]}")
        else:
            self._ncols[table] = ncols
        exact_set = {int(col) for col in exact_cols}
        assert all(0 <= col < ncols for col in exact_set), (
            f"exact column index out of range for {table}: {sorted(exact_set)}")
        norm_cells: list[list[float]] = []
        for cell in cells:
            vals: list[float] = []

            def _collect(value) -> None:
                if value is None:
                    return
                if hasattr(value, "tolist"):
                    value = value.tolist()
                if isinstance(value, (list, tuple)):
                    for item in value:
                        _collect(item)
                else:
                    fval = float(value)
                    assert math.isfinite(fval), (
                        f"non-finite expected value bound for {table}: "
                        f"row {key!r}: {value!r}")
                    vals.append(fval)

            _collect(cell)
            norm_cells.append(vals)
        exact_rules: dict[tuple[int, int], tuple] = {}
        for col in exact_set:
            for pos in range(len(norm_cells[col])):
                exact_rules[(col, pos)] = ("canonical", None)
        if exact_positions is not None:
            for key_pair, spec in exact_positions.items():
                assert isinstance(key_pair, tuple) and len(key_pair) == 2, (
                    f"exact_positions key must be (col, pos): {key_pair!r}")
                col, pos = int(key_pair[0]), int(key_pair[1])
                assert 0 <= col < ncols, (
                    f"exact position column out of range for {table}: {col}")
                assert 0 <= pos < len(norm_cells[col]), (
                    f"exact position out of range for {table} row {key!r} "
                    f"col {col}: {pos}")
                if spec is None:
                    exact_rules[(col, pos)] = ("canonical", None)
                else:
                    assert isinstance(spec, int) and not isinstance(spec, bool) \
                        and spec >= 0, (
                            f"exact precision must be a non-negative integer: {spec!r}")
                    bind_tol = Decimal(5).scaleb(-(spec + 1))
                    assert bind_tol.is_finite()
                    exact_rules[(col, pos)] = ("precision", bind_tol)
        unit_rules: dict[tuple[int, int], str] = {}
        if unit_positions is not None:
            for key_pair, expected_unit in unit_positions.items():
                assert isinstance(key_pair, tuple) and len(key_pair) == 2, (
                    f"unit_positions key must be (col, pos): {key_pair!r}")
                col, pos = int(key_pair[0]), int(key_pair[1])
                assert 0 <= col < ncols, (
                    f"unit position column out of range for {table}: {col}")
                assert 0 <= pos < len(norm_cells[col]), (
                    f"unit position out of range for {table} row {key!r} "
                    f"col {col}: {pos}")
                assert isinstance(expected_unit, str), (
                    f"expected unit must be a string: {expected_unit!r}")
                unit_rules[(col, pos)] = expected_unit
        self._rows[table][key] = norm_cells
        self._exact[table][key] = exact_rules
        self._units[table][key] = unit_rules

    @staticmethod
    def _token_tolerance(token: str) -> float:
        """Display-precision tolerance for computed values.

        Decimal and scientific-notation displays use one unified rule: half a
        unit in the last mantissa digit scaled by the exponent, capped at
        1e-6 plus the same small absolute tick. Equivalent values such as
        ``0.914286`` and ``9.14286e-01`` therefore receive identical tolerance.
        """
        t = token.lower()
        if "e" in t:
            mantissa, exponent = t.split("e", 1)
            exp = int(exponent)
            decimals = (len(mantissa.split(".", 1)[1])
                        if "." in mantissa else 0)
            half = 0.5 * (10.0 ** (exp - decimals))
            return min(1e-6, half) + 1e-12
        if "." in t:
            decimals = len(t.split(".", 1)[1])
            return min(1e-6, 0.5 * (10.0 ** (-decimals))) + 1e-12
        return 1e-12

    @staticmethod
    def _decimal_display_tolerance(token: str) -> Decimal:
        """Half-unit tolerance implied by a rendered token's own digits.

        Used only to tighten (never relax) a bind-time precision tolerance
        when a rendered token carries more decimal detail than the bound
        contract precision.
        """
        t = token.lower()
        if "e" in t:
            mantissa, exponent = t.split("e", 1)
            exp = int(exponent)
            decimals = (len(mantissa.split(".", 1)[1])
                        if "." in mantissa else 0)
            return Decimal(5).scaleb(exp - decimals - 1)
        if "." in t:
            decimals = len(t.split(".", 1)[1])
            return Decimal(5).scaleb(-decimals - 1)
        return Decimal(0)

    def verify(self, items) -> dict[str, int]:
        texts = []
        for item in items:
            if isinstance(item, str):
                texts.append(item)
            else:
                ctype = getattr(item, "cell_type", None)
                if ctype is None and isinstance(item, dict):
                    ctype = item.get("cell_type")
                if ctype == "markdown":
                    src = getattr(item, "source", None)
                    if src is None and isinstance(item, dict):
                        src = item.get("source", "")
                    if isinstance(src, list):
                        src = "".join(src)
                    texts.append(src)
        parsed = _parse_numbered_tables(texts)
        counts: dict[str, int] = {}
        for tid in self.required_tables:
            assert tid in parsed, f"required numbered table missing: {tid}"
            table_obj = parsed[tid]
            header = table_obj["header"]
            rows = table_obj["rows"]
            assert rows, f"numbered table has no data rows: {tid}"
            assert self._rows[tid], f"no rows bound for {tid}"
            assert tid in self._headers, f"expected header not bound for {tid}"
            expected_header = self._headers[tid]
            assert len(header) == len(expected_header) == self._ncols[tid], (
                f"header column count mismatch in {tid}: got {len(header)}, "
                f"expected {len(expected_header)}, bound data columns "
                f"{self._ncols[tid]}")
            for col, (got_cell, exp_cell) in enumerate(
                    zip(header, expected_header)):
                got_norm = self._normalize_header(got_cell)
                assert got_norm == exp_cell, (
                    f"header mismatch in {tid} col {col}: got {got_cell!r}, "
                    f"expected {exp_cell!r}")
            parsed_map: dict[str, list[str]] = {}
            for row in rows:
                assert row, f"empty row in {tid}"
                key = self._canonical(row[0])
                assert key not in parsed_map, (
                    f"duplicate row key {key!r} in {tid}")
                parsed_map[key] = row
            expected_keys = set(self._rows[tid])
            got_keys = set(parsed_map)
            missing = sorted(expected_keys - got_keys)
            extra = sorted(got_keys - expected_keys)
            assert not missing, f"missing required rows in {tid}: {missing}"
            assert not extra, f"unexpected rows in {tid}: {extra}"
            for key, exp_cells in self._rows[tid].items():
                row = parsed_map[key]
                exact_rules = self._exact[tid][key]
                assert len(row) == len(exp_cells), (
                    f"column count mismatch in {tid} row {key!r}: "
                    f"{len(row)} vs {len(exp_cells)}")
                for col, (cell, exp_vals) in enumerate(zip(row, exp_cells)):
                    cleaned = _normalize_numeric_cell(cell)
                    matches = list(_NUM_TOKEN_RE.finditer(cleaned))
                    tokens = [m.group(1) for m in matches]
                    units = [(m.group(2) or "") for m in matches]
                    array_unit_positions: set[int] = set()
                    for am in _ARRAY_UNIT_RE.finditer(cleaned):
                        body_start, body_end = am.span("body")
                        array_unit = am.group(2)
                        array_tail = _unit_right_suffix(cleaned, am.end(2))
                        if array_tail:
                            array_unit = array_unit + array_tail
                        for idx, m in enumerate(matches):
                            if (body_start <= m.start() and m.end() <= body_end
                                    and not m.group(2)):
                                units[idx] = array_unit
                                array_unit_positions.add(idx)
                    assert len(tokens) == len(exp_vals), (
                        f"numeric token count mismatch in {tid} row {key!r} "
                        f"col {col}: got {tokens}, expected {exp_vals}; cell={cell[:120]!r}")
                    unit_rules = self._units[tid][key]
                    for pos, (token, exp_val) in enumerate(zip(tokens, exp_vals)):
                        val = float(token)
                        assert math.isfinite(val), (
                            f"non-finite numeric token in {tid} row {key!r} "
                            f"col {col} pos {pos}: got {token!r}; "
                            f"cell={cell[:120]!r}")
                        assert math.isfinite(float(exp_val)), (
                            f"non-finite expected value in {tid} row {key!r} "
                            f"col {col} pos {pos}: expected {exp_val!r}")
                        if (col, pos) in unit_rules:
                            expected_unit = unit_rules[(col, pos)]
                            got_unit = units[pos]
                            tail_suffix = _numeric_tail_suffix(
                                cleaned, matches[pos])
                            if expected_unit == "":
                                if not got_unit and tail_suffix:
                                    got_unit = tail_suffix
                                assert got_unit == "", (
                                    f"unit mismatch in {tid} row {key!r} col "
                                    f"{col} pos {pos}: got {got_unit!r}, "
                                    f"expected ''; cell={cell[:120]!r}")
                            else:
                                if pos in array_unit_positions:
                                    if tail_suffix:
                                        assert False, (
                                            f"unit mismatch in {tid} row "
                                            f"{key!r} col {col} pos {pos}: got "
                                            f"{tail_suffix!r}, expected "
                                            f"{expected_unit!r}; "
                                            f"cell={cell[:120]!r}")
                                    display_unit = got_unit
                                    assert got_unit == expected_unit, (
                                        f"unit mismatch in {tid} row {key!r} "
                                        f"col {col} pos {pos}: got "
                                        f"{display_unit!r}, expected "
                                        f"{expected_unit!r}; "
                                        f"cell={cell[:120]!r}")
                                else:
                                    unit_token = _unit_token_after_core(
                                        cleaned, matches[pos])
                                    display_unit = unit_token or got_unit
                                    assert unit_token == expected_unit, (
                                        f"unit mismatch in {tid} row {key!r} "
                                        f"col {col} pos {pos}: got "
                                        f"{display_unit!r}, expected "
                                        f"{expected_unit!r}; "
                                        f"cell={cell[:120]!r}")
                        rule = exact_rules.get((col, pos))
                        if rule is None:
                            tol = self._token_tolerance(token)
                            assert math.isfinite(tol), (
                                f"non-finite tolerance in {tid} row {key!r} "
                                f"col {col} pos {pos}: token {token!r}, "
                                f"tol {tol!r}")
                            assert abs(val - float(exp_val)) <= tol, (
                                f"numeric mismatch in {tid} row {key!r} col "
                                f"{col} pos {pos}: got {token}, expected "
                                f"{exp_val}; cell={cell[:120]!r}")
                        else:
                            kind, bind_tol = rule
                            token_dec = Decimal(token)
                            exp_dec = Decimal(str(float(exp_val)))
                            assert token_dec.is_finite() and exp_dec.is_finite()
                            if kind == "canonical":
                                assert token_dec == exp_dec, (
                                    f"numeric mismatch (exact contract) in {tid} "
                                    f"row {key!r} col {col} pos {pos}: got "
                                    f"{token}, expected {exp_val}; "
                                    f"cell={cell[:120]!r}")
                            else:
                                token_tol = self._decimal_display_tolerance(token)
                                effective_tol = (bind_tol if bind_tol <= token_tol
                                                 else token_tol)
                                assert effective_tol.is_finite()
                                assert (abs(token_dec - exp_dec)
                                        <= effective_tol), (
                                    f"numeric mismatch in {tid} row {key!r} "
                                    f"col {col} pos {pos}: got {token}, "
                                    f"expected {exp_val}; cell={cell[:120]!r}")
            counts[tid] = len(rows)
        return counts


# ---------------------------------------------------------------------------
# Repo source slices
# ---------------------------------------------------------------------------

def repo_slice(module_filename: str, func_name: str) -> dict:
    """Extract a top-level function verbatim from toyreg/<module_filename>."""
    path = TOYREG / module_filename
    src = read_text(path)
    lines = src.splitlines()
    tree = ast.parse(src)
    node = None
    for item in tree.body:
        if isinstance(item, ast.FunctionDef) and item.name == func_name:
            node = item
            break
    assert node is not None, f"{func_name} not found in {module_filename}"
    source = "\n".join(lines[node.lineno - 1:node.end_lineno])
    return {
        "file": f"toyrepo/toyreg/{module_filename}",
        "function": func_name,
        "line_start": int(node.lineno),
        "line_end": int(node.end_lineno),
        "file_sha256": sha256_file(path),
        "source": source,
        "source_sha256": sha256_bytes(source.encode("utf-8")),
    }


def provenance_md(info: dict, lang: str = "en") -> str:
    short = info["file_sha256"][:12]
    if lang == "zh":
        return (
            f"**源切片**：`{info['file']}` 中的函数 `{info['function']}`，"
            f"第 {info['line_start']}–{info['line_end']} 行；"
            f"文件 SHA-256 `{short}…`。以下代码逐字取自仓库（含原文档字符串），"
            f"未作改动。")
    return (
        f"**Source slice**: function `{info['function']}` from "
        f"`{info['file']}`, lines {info['line_start']}–{info['line_end']}; "
        f"file SHA-256 `{short}…`. The code below is verbatim from the "
        f"repository (including its original docstring) and is not edited.")


def slice_provenance_rows(slices: list[dict]) -> str:
    lines = [
        "| file | function | lines | source SHA-256 (prefix) | file SHA-256 |",
        "|---|---|---|---|---|",
    ]
    for info in slices:
        lines.append(
            f"| `{info['file']}` | `{info['function']}` | "
            f"{info['line_start']}–{info['line_end']} | "
            f"`{info['source_sha256'][:16]}` | "
            f"`{info['file_sha256'][:16]}` |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data payloads embedded in notebook cells
# ---------------------------------------------------------------------------

def _b64_literal(data: bytes, width: int = 96) -> str:
    encoded = base64.b64encode(data).decode("ascii")
    chunks = [encoded[i:i + width] for i in range(0, len(encoded), width)]
    return "(\n" + "\n".join(f'    "{chunk}"' for chunk in chunks) + "\n)"


def json_payload_cell(obj: dict) -> tuple[str, str]:
    """Pack a JSON dict into a collapsed code cell; returns (source, sha)."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    canonical_bytes = canonical.encode("utf-8")
    sha = sha256_bytes(canonical_bytes)
    packed = zlib.compress(canonical_bytes)
    source = "\n".join([
        "# Collapsed data payload: frozen expectations and metadata; expand to inspect.",
        "import base64",
        "import hashlib",
        "import json",
        "import zlib",
        "",
        f"_PAYLOAD_B64 = {_b64_literal(packed)}",
        f'PAYLOAD_SHA256 = "{sha}"',
        "PAYLOAD = json.loads(",
        "    zlib.decompress(base64.b64decode(_PAYLOAD_B64)).decode(\"utf-8\"))",
        "assert hashlib.sha256(",
        "    json.dumps(PAYLOAD, sort_keys=True, separators=(\",\", \":\")).encode(\"utf-8\")",
        ").hexdigest() == PAYLOAD_SHA256",
    ])
    return source, sha


def npz_payload_cell(npz_bytes: bytes, expected_sha: str) -> str:
    """Pack the frozen npz file into a collapsed code cell."""
    packed = zlib.compress(npz_bytes)
    source = "\n".join([
        "# Collapsed data payload: frozen signal arrays (data-only npz, allow_pickle=False).",
        "import base64",
        "import hashlib",
        "import io",
        "import zlib",
        "import numpy as np",
        "",
        f"_SIGNAL_NPZ_B64 = {_b64_literal(packed)}",
        f'_SIGNAL_NPZ_SHA256 = "{expected_sha}"',
        "_SIGNAL_NPZ_BYTES = zlib.decompress(base64.b64decode(_SIGNAL_NPZ_B64))",
        "assert hashlib.sha256(_SIGNAL_NPZ_BYTES).hexdigest() == _SIGNAL_NPZ_SHA256",
        "with np.load(io.BytesIO(_SIGNAL_NPZ_BYTES), allow_pickle=False) as _npz:",
        '    NOISY = _npz["noisy"].copy()',
        '    CLEAN = _npz["clean"].copy()',
    ])
    return source


# ---------------------------------------------------------------------------
# Cell construction
# ---------------------------------------------------------------------------

def md_cell(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code_cell(text: str, role: str, hidden: bool = False) -> nbf.NotebookNode:
    cell = nbf.v4.new_code_cell(text.strip())
    cell.metadata["r2n"] = {"role": role}
    if hidden:
        cell.metadata["jupyter"] = {"source_hidden": True}
    return cell


def plot_style_source() -> str:
    return read_text(PLOT_STYLE_PATH).strip()


GUARD_SOURCE = """\
# === Optional: Colab environment setup (skipped automatically in local offline runs) ===
import sys
if "google.colab" in sys.modules:
    import subprocess
    # No extra Python packages are required beyond the Colab preinstalled stack.
    # Install Noto CJK fonts so the shared font chain resolves consistently.
    subprocess.run(["apt-get", "-y", "-q", "install", "fonts-noto-cjk"], check=False)
    from matplotlib import font_manager
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
"""


def palette_source() -> str:
    return """\
# Domain semantic colors (Okabe-Ito palette; see the style contract, section 6).
SEMANTIC_COLORS.update({
    "clean": "#000000",
    "noisy": "#999999",
    "moving_average": "#E69F00",
    "savgol": "#0072B2",
    "wavelet": "#009E73",
    "wavelet_cs": "#CC79A7",
    "truth": "#000000",
    "class_a": "#D55E00",
    "class_b": "#56B4E9",
    "adaptive_threshold": "#D55E00",
    "fixed_threshold": "#0072B2",
    "true_positive": "#0072B2",
    "false_positive": "#000000",
    "misclassified": "#000000",
})
_SELECTED_FONT = pub_style()
"""


SETUP_SOURCE_COMMON = """\
import hashlib
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=6, suppress=True)


def assert_same_shape(actual, expected, label="sequence"):
    if hasattr(actual, "shape") and hasattr(expected, "shape"):
        assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    else:
        assert len(actual) == len(expected), (label, len(actual), len(expected))
    return actual


def assert_close_sequence(actual, expected, *, atol=1e-12, rtol=0.0, label="sequence"):
    assert_same_shape(actual, expected, label)
    for _i, (_a, _e) in enumerate(zip(actual, expected)):
        assert abs(float(_a) - float(_e)) <= atol + rtol * abs(float(_e)), (
            label, _i, _a, _e)
    return actual


def assert_equal_sequence(actual, expected, label="sequence"):
    assert_same_shape(actual, expected, label)
    for _i, (_a, _e) in enumerate(zip(actual, expected)):
        assert _a == _e, (label, _i, _a, _e)
    return actual
"""


# ---------------------------------------------------------------------------
# Bilingual specification checks
# ---------------------------------------------------------------------------

def ast_dump(source: str) -> str:
    return ast.dump(ast.parse(source), include_attributes=False)


def _numbers_from_markdown(text: str) -> dict:
    headings = re.findall(r"^#{2,3}\s+(\d+(?:\.\d+)?)\b", text, flags=re.M)
    equations = re.findall(r"\\tag\{(\d+)\}", text)
    tables = re.findall(r"(?:Table|表)\s*(\d+\.\d+)", text)
    figures = re.findall(r"(?:Figure|图)\s*(\d+\.\d+)", text)
    return {
        "headings": headings,
        "equations": equations,
        "tables": sorted(tables),
        "figures": sorted(figures),
    }


def check_pair_specs(specs: list[dict]) -> None:
    """Enforce bilingual parity gates on the shared cell specification."""
    assert len(specs) >= 10
    for idx, spec in enumerate(specs):
        zh, en = spec["zh"], spec["en"]
        if spec["kind"] == "code":
            role = spec["role"]
            if role in ("guard", "setup", "style", "palette", "data_payload",
                        "data", "slice", "env"):
                assert zh == en, f"cell {idx} role={role} must be byte-identical"
            elif role == "catalog":
                zh_val = ast.literal_eval(ast.parse(zh).body[0].value)
                en_val = ast.literal_eval(ast.parse(en).body[0].value)
                assert isinstance(zh_val, dict) and isinstance(en_val, dict)
                assert set(zh_val) == set(en_val), f"catalog keys differ at cell {idx}"
                for key in zh_val:
                    zv, ev = zh_val[key], en_val[key]
                    assert type(zv) is type(ev), f"catalog type mismatch at {key}"
                    if isinstance(zv, str):
                        continue
                    assert isinstance(zv, list) and all(isinstance(x, str) for x in zv)
                    assert isinstance(ev, list) and len(zv) == len(ev)
                    assert all(isinstance(x, str) for x in ev)
            elif role == "teaching":
                assert ast_dump(zh) == ast_dump(en), (
                    f"teaching cell {idx} AST differs across locales")
            else:
                raise AssertionError(f"unknown code role: {role}")
    zh_md = {"headings": [], "equations": [], "tables": [], "figures": []}
    en_md = {"headings": [], "equations": [], "tables": [], "figures": []}
    for spec in specs:
        if spec["kind"] != "md":
            continue
        zh_nums = _numbers_from_markdown(spec["zh"])
        en_nums = _numbers_from_markdown(spec["en"])
        for key in zh_md:
            zh_md[key].extend(zh_nums[key])
            en_md[key].extend(en_nums[key])
    for key in zh_md:
        assert zh_md[key] == en_md[key], (
            f"markdown numbering mismatch for {key}: {zh_md[key]} vs {en_md[key]}")


# ---------------------------------------------------------------------------
# Execution, post-checks, output helpers
# ---------------------------------------------------------------------------

def execute_and_save(cells: list, out_path: Path) -> tuple[nbf.NotebookNode, dict]:
    book = nbf.v4.new_notebook(cells=cells, metadata=dict(KERNEL_METADATA))
    client = NotebookClient(
        book, kernel_name="python3", timeout=600,
        resources={"metadata": {"path": str(NB_DIR)}},
    )
    client.execute()
    nbf.validate(book)
    n_code = 0
    n_images = 0
    for idx, cell in enumerate(book.cells):
        if cell.cell_type != "code":
            continue
        n_code += 1
        cell.outputs = [out for out in cell.outputs if not font_notice(out)]
        assert cell.get("execution_count") is not None, (
            f"{out_path.name}: cell {idx} was not executed")
        for output in cell.get("outputs", []):
            otype = output.get("output_type")
            assert otype != "error", (
                f"{out_path.name}: cell {idx} error: "
                f"{output.get('ename')}: {output.get('evalue')}")
            if otype == "stream":
                text = output.get("text", "")
                assert "Glyph" not in text and "findfont" not in text, (
                    f"{out_path.name}: glyph/findfont warning in cell {idx}: {text[:400]}")
            if otype in ("execute_result", "display_data"):
                data = output.get("data", {})
                if "image/png" in data:
                    n_images += 1
                text = data.get("text/plain", "")
                if isinstance(text, list):
                    text = "".join(text)
                assert "Glyph" not in text and "findfont" not in text, (
                    f"{out_path.name}: glyph/findfont warning in cell {idx}: {text[:400]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        nbf.write(book, handle)
    stats = {
        "cells": len(book.cells),
        "code_cells": n_code,
        "figures": n_images,
        "bytes": out_path.stat().st_size,
    }
    print(f"[built] {out_path.name}: {stats['cells']} cells "
          f"({n_code} code), {n_images} figures, {stats['bytes']} bytes")
    return book, stats


def markdown_outputs(book: nbf.NotebookNode) -> list[str]:
    return [cell.source for cell in book.cells if cell.cell_type == "markdown"]


def text_outputs(book: nbf.NotebookNode) -> list[str]:
    texts = []
    for cell in book.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            otype = output.get("output_type")
            if otype == "stream":
                texts.append(output.get("text", ""))
            elif otype in ("execute_result", "display_data"):
                text = output.get("data", {}).get("text/plain", "")
                if isinstance(text, list):
                    text = "".join(text)
                if text:
                    texts.append(text)
    return texts


def numeric_token_sequence(book: nbf.NotebookNode) -> list[str]:
    seq = []
    for text in text_outputs(book):
        for line in text.splitlines():
            if line.strip().startswith("[env]"):
                continue
            seq.extend(re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", line))
    return seq


def chain_lines(book: nbf.NotebookNode) -> list[str]:
    lines = []
    for text in text_outputs(book):
        for line in text.splitlines():
            if line.startswith("CHAIN "):
                lines.append(line.strip())
    return lines


def grade_count(book: nbf.NotebookNode, regex: str) -> int:
    pat = re.compile(regex)
    return sum(len(pat.findall(cell.source)) for cell in book.cells
               if cell.cell_type == "markdown")


# ---------------------------------------------------------------------------
# Slice extraction from finalized notebooks (used by the overview builder)
# ---------------------------------------------------------------------------

def extract_function_from_notebook(nb_path: Path, func_name: str) -> dict:
    """Extract a top-level function source from code cells by content (AST)."""
    book = nbf.read(str(nb_path), as_version=4)
    found = []
    for cell_index, cell in enumerate(book.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        lines = src.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                source = "\n".join(lines[node.lineno - 1:node.end_lineno])
                found.append({
                    "source": source,
                    "cell_index": cell_index,
                    "cell_role": cell.metadata.get("r2n", {}).get("role"),
                    "source_sha256": sha256_bytes(source.encode("utf-8")),
                })
    assert len(found) == 1, (
        f"expected exactly one {func_name} in {nb_path.name}, got {len(found)}")
    return found[0]


def parse_chain_line(line: str) -> dict:
    """Parse a standardized CHAIN line into key -> raw string value.

    Duplicate keys are a hard error rather than last-value-wins.
    """
    assert line.startswith("CHAIN ")
    body = line.split(":", 1)[1].strip()
    matches = list(re.finditer(r"([a-zA-Z_][a-zA-Z0-9_]*)=", body))
    out = {}
    for idx, match in enumerate(matches):
        key = match.group(1)
        if key in out:
            raise ValueError(f"duplicate CHAIN field {key!r} in line: {line[:180]}")
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        out[key] = body[start:end].strip()
    return out

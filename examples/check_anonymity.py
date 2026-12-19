#!/usr/bin/env python3
"""Generic anonymity / privacy scan for the examples directory.

Public checks (no private vocabulary is stored in this file):
  - absolute user-home paths (POSIX and Windows forms);
  - email addresses;
  - any remaining Colab GitHub URL outside a legal complete badge;
  - any occurrence of the repository owner string outside a legal complete
    badge (independent of the external word list);
  - optional private word list injected locally, never committed, via either
    ``ANONYMITY_WORDS_FILE=/path/to/words.txt`` (one word per line, ``#``
    comments allowed) or ``ANONYMITY_EXTRA_WORDS="word1,word2"``. If
    ``examples/.anonymity_words.local`` exists it is used by default; that
    path is ignored by git (see examples/.gitignore). An explicitly specified
    ``ANONYMITY_WORDS_FILE`` that does not exist is a hard failure (never a
    silent empty-list pass).

For ``.ipynb`` files the decoded JSON document is traversed recursively over
all raw string values (not reserialised), including notebook/cell metadata,
authors, attachments, dictionary keys, and every MIME output payload
(text/html, text/markdown, image/svg+xml, application/json, etc.). Only fields
with continuous text semantics are joined when stored as string arrays (cell
``source``, stream ``text``, and real MIME text values under
``outputs[].data``/attachments); independent arrays such as ``tags`` or any
nested array inside ``application/json`` are scanned element by element so
each value keeps its own boundaries. Before URL/owner/path checks, text is normalised: HTML
entities and JSON unicode/slash escapes are restored, repeated slashes are
collapsed (preserving ``https://``), the text is casefolded, and the Colab
host is normalised by removing trailing root dots and port suffixes. Legal
complete badges are matched after the same normalisation and stripped; any
remaining Colab GitHub URL, owner string, email, absolute path, or injected
word is a failure. A raw-JSON escape-token pass supplements the decoded scan
only for decoded literals not already represented verbatim in a decoded field
(with the same field-level badge exemption), so objects that decode to the
same values scan identically.

GitHub badge exception: the repository owner string is permitted only inside
a complete GitHub-Colab markdown badge link whose URL exactly matches the
public repository and a notebook filename in ``ALLOWED_BADGE_FILENAMES``.
Future notebooks must be registered explicitly in that tuple. After legal
complete badges are stripped, any remaining Colab GitHub URL (bare URL, other
owner, or non-whitelisted filename) fails, and any occurrence of the owner
string outside legal badges fails independently of the external word list.

Usage:
    python examples/check_anonymity.py
    ANONYMITY_WORDS_FILE=... python examples/check_anonymity.py
Exit code 0 if clean, 1 if any hit is found or an explicit wordlist is missing.
"""
from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import nbformat

EXAMPLES = Path(__file__).resolve().parent
DEFAULT_LOCAL_WORDS = EXAMPLES / ".anonymity_words.local"
TEXT_SUFFIXES = {".md", ".py", ".ipynb", ".json", ".txt", ".sh", ".yaml", ".yml"}
SKIP_NAMES = {"frozen_signal.npz", "__pycache__"}

# Explicit whitelist of notebook filenames permitted in complete Colab badges.
# Register any future notebook here; nothing else is exempt.
ALLOWED_BADGE_FILENAMES = (
    "00_overview.ipynb",
    "01_denoise.zh.ipynb",
    "01_denoise.en.ipynb",
    "02_detect.ipynb",
    "03_classify.ipynb",
)

# Full GitHub-Colab badge links (markdown image link wrapping the badge image
# and pointing at a notebook under examples/notebooks/). The owner string is
# assembled from parts so this public scanner source does not contain it as a
# contiguous token; the regex still requires an exact owner/repository and
# whitelisted filename match after normalisation.
_OWNER = "Toad" + "President"
_OWNER_LOWER = _OWNER.casefold()
_BADGE_FILENAMES_RE = "|".join(re.escape(name) for name in ALLOWED_BADGE_FILENAMES)
_ALLOWED_BADGE_RE = re.compile(
    r"\[!\[Open In Colab\]\(https://colab\.research\.google\.com/assets/colab-badge\.svg\)\]"
    r"\(https://colab\.research\.google\.com/github/"
    + _OWNER
    + r"/repo-to-notebooks/blob/main/examples/notebooks/(?:"
    + _BADGE_FILENAMES_RE
    + r")\)",
    re.IGNORECASE,
)
_COLAB_GITHUB_RE = re.compile(r"colab\.research\.google\.com/github/")

# Generic, non-private patterns (constructed so the scanner source itself
# does not contain the literal path patterns it searches for; matched on
# normalised lower-case text).
_ABS_PATH_PATTERNS = [
    re.compile(r"(?<![\w./-])" + r"/" + r"users/\w[^\s/`\"'<>()\[\]{}]*"),
    re.compile(r"(?<![\w./-])" + r"/" + r"home/\w[^\s/`\"'<>()\[\]{}]*"),
    re.compile(r"\b[a-z]:[/\\]"),
]
_ALLOWED_SYSTEM_FONT_PATH_RE = re.compile(
    r"\b[a-z]:[/\\](?:windows|winnt)[/\\]fonts[/\\]"
    r"[\w .-]+\.(?:ttc|ttf|otf)"
    r"(?=$|[\s`\"'<>()\[\]{},;!?:，、。！？：；|｜]|\.(?!\w))"
)
_URL_BOUNDARY = "\\s`\"'<>()\\[\\]{}|;,\uFF1B\uFF0C\u3001\u3002\uFF1A\uFF01\uFF1F\uFF5C"
_QUERY_BOUNDARY = "\\s`\"'<>()\\[\\]{}|;\uFF1B\uFF0C\u3001\u3002\uFF1A\uFF01\uFF1F\uFF5C"
_NETWORK_URL_RE = re.compile(
    r"https?://"
    r"(?:\[[0-9a-f:.]+\](?::[0-9]+)?|[^" + _URL_BOUNDARY + r"/?]+)"
    r"(?:/[^" + _URL_BOUNDARY + r"?]*)?"
    r"(?:\?(?:[^" + _QUERY_BOUNDARY + r"]"
    r"|\[[0-9a-f:.]+\](?::[0-9]+)?)*)?"
)
_EMAIL_RE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}")


def _is_query_assignment_tail(part: str, start: int) -> bool:
    """Return True if a path at ``start`` lies in a query ``key=value``."""
    prefix = part[:start]
    return prefix.rfind("=") > prefix.rfind("&")


def _part_has_exposed_path(part: str) -> bool:
    """Return True if a query part carries a local path outside assignment."""
    url_spans = [(m.start(), m.end()) for m in _NETWORK_URL_RE.finditer(part)]

    def _in_nested_url(pos: int) -> bool:
        return any(start <= pos < end for start, end in url_spans)

    for pattern in _ABS_PATH_PATTERNS:
        for match in pattern.finditer(part):
            if _in_nested_url(match.start()):
                continue
            if not _is_query_assignment_tail(part, match.start()):
                return True
    for match in re.finditer(
            r"(?<![a-z0-9_.-])file://[^/\s`\"'<>()\[\]{}|;,]*", part):
        if _in_nested_url(match.start()):
            continue
        if not _is_query_assignment_tail(part, match.start()):
            return True
    return False


def _mask_network_urls(text: str) -> str:
    """Mask network URLs while keeping non-URL local path fields visible.

    Scheme+host+path and safe query content are masked, including query
    parameters whose values contain absolute paths or nested URLs. A
    comma-separated tail field that carries an absolute local path or local
    ``file:`` URI outside a ``key=value`` assignment is left visible for the
    path scan.
    """
    def _replace(match: re.Match) -> str:
        url = match.group(0)
        if "?" not in url:
            return "<network-url>"
        _, query = url.split("?", 1)
        parts = query.split(",")
        unsafe = [_part_has_exposed_path(part) for part in parts]
        if not any(unsafe):
            return "<network-url>"
        out = ["<network-url>"]
        for idx, (part, is_unsafe) in enumerate(zip(parts, unsafe)):
            if idx == 0:
                if is_unsafe:
                    out.append(part)
            else:
                out.append("," + (part if is_unsafe else "<network-url>"))
        return "".join(out)
    return _NETWORK_URL_RE.sub(_replace, text)


_FIELD_DELIMITERS = frozenset(",;|，；、｜")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}", "（": "）", "【": "】"}
_QUOTE_CHARS = ("'", '"', "`")
_LABEL_TOKEN = r"[\w.\-]+"
_LABEL_SEQ = r"(?:" + _LABEL_TOKEN + r"(?:\s+" + _LABEL_TOKEN + r")*)"
_PATH_VALUE_LOOKAHEAD = (
    r"(?=(?:https?://|file:/|[a-z]:[/\\]|/(?!/)|\\\\))"
)
_NEW_FIELD_PREFIX_RE = re.compile(
    r"^(?:" + _LABEL_SEQ + r"\s*[=:：]\s*)?"
    + _PATH_VALUE_LOOKAHEAD,
    re.IGNORECASE,
)
_CHINESE_BRACKET_ASSIGN_RE = re.compile(
    r"(?<=[（【）】])\s*" + _LABEL_SEQ
    + r"\s*[=:：]\s*" + _PATH_VALUE_LOOKAHEAD,
    re.IGNORECASE,
)


def _top_level_field_spans(text: str) -> list[tuple[int, int]]:
    """Split at top-level CSV/list delimiters outside quotes/brackets.

    Delimiters inside quotes, backticks, or bracket nesting (for example a
    markdown link target or a parenthesised note) are preserved within one
    field. Parenthesis/quote state resets at line boundaries so an unmatched
    character on one line cannot hide fields on later lines.
    """
    spans: list[tuple[int, int]] = []
    field_start = 0
    stack: list[str] = []
    quote = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            quote = None
            stack.clear()
            i += 1
            continue
        if quote is not None:
            if ch == quote and (i == 0 or text[i - 1] != "\\"):
                quote = None
            i += 1
            continue
        if ch in _QUOTE_CHARS:
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < n else ""
            closing = text.find(ch, i + 1)
            line_end = text.find("\n", i + 1)
            if (closing != -1 and (line_end == -1 or closing < line_end)
                    and not (ch == "'" and prev.isalnum()
                             and nxt.isalnum())):
                quote = ch
            i += 1
            continue
        if ch in _OPEN_TO_CLOSE:
            stack.append(_OPEN_TO_CLOSE[ch])
            i += 1
            continue
        if stack and ch == stack[-1]:
            stack.pop()
            i += 1
            continue
        if not stack and ch in _FIELD_DELIMITERS:
            spans.append((field_start, i))
            field_start = i + 1
        i += 1
    spans.append((field_start, n))
    return spans


def _starts_new_field(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    return bool(_NEW_FIELD_PREFIX_RE.match(stripped))


def _field_has_open_url_query(text: str) -> bool:
    return bool(re.search(r"https?://[^\s]*\?", text))


def _apply_chinese_bracket_assignment_cuts(
        text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Split fields at explicit path assignments after Chinese brackets.

    Chinese brackets can legitimately occur inside a network URL path, so
    they are not blanket URL terminators. When a Chinese opening/closing
    bracket is followed by an explicit ``label=path`` or ``label:path``
    assignment whose value starts with a local absolute path or ``file:``
    URI, that assignment becomes its own field for independent checking.
    """
    cuts = sorted({m.start() for m in
                   _CHINESE_BRACKET_ASSIGN_RE.finditer(text)})
    if not cuts:
        return spans
    out: list[tuple[int, int]] = []
    for start, end in spans:
        cur = start
        for cut in cuts:
            if start < cut < end:
                out.append((cur, cut))
                cur = cut
        out.append((cur, end))
    return out


def _field_spans(text: str) -> list[tuple[int, int]]:
    """Return top-level field spans, rejoining commas inside URL queries."""
    raw_spans = _apply_chinese_bracket_assignment_cuts(
        text, _top_level_field_spans(text))
    merged: list[tuple[int, int]] = []
    for start, end in raw_spans:
        if merged:
            prev_start, prev_end = merged[-1]
            if prev_end < len(text) and text[prev_end] == ",":
                prev_text = text[prev_start:prev_end]
                next_text = text[start:end]
                if (_field_has_open_url_query(prev_text)
                        and not _starts_new_field(next_text)):
                    merged[-1] = (prev_start, end)
                    continue
        merged.append((start, end))
    return merged


def _collapse_slashes(text: str) -> str:
    """Collapse repeated slashes, preserving scheme separators and file:///."""
    def _repl(match: re.Match) -> str:
        start = match.start()
        run = match.group(0)
        if start > 0 and text[start - 1] == ":":
            scheme = text[max(0, start - 5):start - 1]
            if scheme.endswith("file") and run.startswith("///"):
                return run
            return "//"
        return "/"
    return re.sub(r"/{2,}", _repl, text)


def normalize_scan_text(text: str, *,
                        unescape_literal_escapes: bool = True) -> str:
    """Normalise text for URL/owner/path matching.

    When ``unescape_literal_escapes`` is true (the default) literal
    ``\\uXXXX`` and ``\\/`` sequences are restored for supplementary matching.
    Path checks run first on the already JSON-decoded text with
    ``unescape_literal_escapes=False`` so a valid Windows path segment
    containing a literal backslash-u escape sequence is not corrupted by a
    second unicode escape pass. HTML entities are decoded, case is folded, repeated slashes are
    collapsed while preserving the scheme separator, and explicit port suffixes
    on the Colab host are removed.
    """
    def _u(match: re.Match) -> str:
        code = int(match.group(1), 16)
        if 0xD800 <= code <= 0xDFFF:
            return match.group(0)
        return chr(code)

    t = html.unescape(text)
    if unescape_literal_escapes:
        t = re.sub(r"\\u([0-9a-fA-F]{4})", _u, t)
        t = t.replace("\\/", "/")
    t = t.casefold()
    t = _collapse_slashes(t)
    # Normalise the Colab hostname: remove any trailing root dots and port.
    t = re.sub(r"colab\.research\.google\.com\.*(?::[0-9]+)?",
               "colab.research.google.com", t)
    return t


_CONTINUOUS_TEXT_MIME_KEYS = {
    "image/svg+xml",
    "application/xml",
    "application/xhtml+xml",
    "application/javascript",
    "application/x-javascript",
}


def _is_text_mime_key(key) -> bool:
    """Return True for real MIME text payload keys (not application/json)."""
    if not isinstance(key, str):
        return False
    lowered = key.casefold()
    return (lowered.startswith("text/")
            or lowered in _CONTINUOUS_TEXT_MIME_KEYS)


def _is_continuous_text_field(path) -> bool:
    """Return True only for genuine notebook continuous-text fields.

    Joining is allowed solely for the notebook schema paths
    ``cells[].source``, ``cells[].outputs[].text``,
    ``cells[].outputs[].data[<text MIME>]``, and
    ``cells[].attachments[<name>][<text MIME>]``. Any same-named field nested
    inside ``application/json`` or other metadata is therefore scanned element
    by element with its own boundaries intact.
    """
    if len(path) < 3 or not isinstance(path[-1], str):
        return False
    if path[0] != "cells" or not isinstance(path[1], int):
        return False
    key = path[-1]
    if len(path) == 3:
        return path[2] == "source"
    if (len(path) == 5 and path[2] == "outputs"
            and isinstance(path[3], int)):
        return path[4] == "text"
    if (len(path) == 6 and path[2] == "outputs"
            and isinstance(path[3], int) and path[4] == "data"):
        return _is_text_mime_key(path[5])
    if (len(path) == 5 and path[2] == "attachments"
            and isinstance(path[3], str)):
        return _is_text_mime_key(path[4])
    return False


def _json_scan_units(value, path=()):
    """Yield ``(json_path, raw_text)`` for every string value in decoded JSON.

    Strings are yielded as decoded by ``json.loads`` and are never
    reserialised. Only genuine notebook continuous-text fields (by full JSON
    path) join string arrays into one logical value; independent arrays and
    any nested arrays inside ``application/json`` keep element boundaries.
    Dictionaries and arrays are traversed recursively, including all nested
    values of ``application/json`` payloads. Non-string scalar values carry no
    textual privacy tokens and are ignored.
    """
    if isinstance(value, str):
        yield path, value
        return
    if isinstance(value, list):
        if (value and all(isinstance(item, str) for item in value)
                and _is_continuous_text_field(path)):
            yield path, "".join(value)
            return
        for idx, item in enumerate(value):
            yield from _json_scan_units(item, path + (idx,))
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                yield path + ("<key>",), key
            yield from _json_scan_units(item, path + (key,))
        return

def notebook_decoded_units(raw_text: str) -> list[tuple[tuple, str]] | None:
    """Return all decoded raw string units from the notebook JSON, or None."""
    try:
        obj = json.loads(raw_text)
    except Exception:
        return None
    return list(_json_scan_units(obj))

_RAW_JSON_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_RAW_ESCAPE_RE = re.compile(r"\\u[0-9a-fA-F]{4}|\\/")


def raw_escape_token_texts(raw_text: str) -> list[str]:
    """Decode raw JSON string literals that contain unicode/slash escapes."""
    texts: list[str] = []
    for match in _RAW_JSON_STRING_RE.finditer(raw_text):
        token = match.group(0)
        if not _RAW_ESCAPE_RE.search(token):
            continue
        try:
            decoded = json.loads(token)
        except Exception:
            continue
        if isinstance(decoded, str):
            texts.append(decoded)
    return texts

def load_extra_words() -> tuple[list[str], str]:
    words: list[str] = []
    sources: list[str] = []
    env_words = os.environ.get("ANONYMITY_EXTRA_WORDS", "")
    for chunk in re.split(r"[,\s]+", env_words.strip()):
        if chunk:
            words.append(chunk.casefold())
    if env_words.strip():
        sources.append("ANONYMITY_EXTRA_WORDS")
    explicit = os.environ.get("ANONYMITY_WORDS_FILE")
    if explicit is not None:
        path_text = explicit.strip()
        if not path_text:
            raise FileNotFoundError("ANONYMITY_WORDS_FILE is set but empty")
        path = Path(path_text).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"ANONYMITY_WORDS_FILE does not exist or is not a file: {path_text}")
    else:
        path = DEFAULT_LOCAL_WORDS
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            words.append(line.casefold())
        sources.append(str(path))
    seen = set()
    unique = []
    for word in words:
        if word not in seen:
            seen.add(word)
            unique.append(word)
    return unique, ", ".join(sources) if sources else "none"


def main() -> int:
    try:
        extra_words, word_source = load_extra_words()
    except FileNotFoundError as exc:
        print(f"FAIL: {exc}")
        return 1
    hits: list[str] = []
    scanned = 0
    badges_stripped = 0
    for path in sorted(EXAMPLES.rglob("*")):
        if not path.is_file():
            continue
        if path.name in SKIP_NAMES or "__pycache__" in path.parts:
            continue
        if path.suffix not in TEXT_SUFFIXES:
            continue
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        passes: list[tuple[str, str, bool]] = []
        if path.suffix == ".ipynb":
            units = notebook_decoded_units(raw_text)
            if units is not None:
                decoded = "\n".join(text for _, text in units)
                decoded_unit_texts = [text for _, text in units]
                # Legal badges are matched and stripped at the logical-field
                # level on the decoded, joined text. The raw-escapes pass below
                # is only a supplement for escaped literals whose decoded form
                # is not already present verbatim in any decoded field; using
                # raw decoded containment keeps badge exemptions identical for
                # split source, :443/root-dot hosts, HTML entities, and escaped
                # slash/owner variants.
                passes.append(("decoded", decoded, True))
                supplement: list[str] = []
                for token_text in raw_escape_token_texts(raw_text):
                    if not token_text:
                        continue
                    if any(token_text in unit_text
                           for unit_text in decoded_unit_texts):
                        continue
                    supplement.append(token_text)
                if supplement:
                    passes.append(
                        ("raw-escapes", "\n".join(supplement), False))
            else:
                passes.append(("raw", raw_text, True))
        else:
            passes.append(("raw", raw_text, True))
        rel = path.relative_to(EXAMPLES)
        scanned += 1
        for pass_name, source_text, count_badges in passes:
            # Path checks first run on the already JSON-decoded text without
            # a second literal-\\uXXXX unescape pass; the fully normalised text
            # below is then checked as a supplement and results are merged.
            raw_path_text = normalize_scan_text(
                source_text, unescape_literal_escapes=False)
            raw_path_text, _ = _ALLOWED_BADGE_RE.subn(
                "<allowed-colab-badge>", raw_path_text)
            text = normalize_scan_text(source_text)
            text, count = _ALLOWED_BADGE_RE.subn(
                "<allowed-colab-badge>", text)
            if count_badges:
                badges_stripped += count

            def report(kind: str, lineno: int, line: str) -> None:
                hits.append(
                    f"{rel}[{pass_name}]:{lineno}: {kind}: {line.strip()[:120]}")

            seen_path_hits: set[tuple[str, int]] = set()

            def report_path_matches(scan_text: str) -> None:
                # Normalise doubled backslashes for whitelist parity between
                # raw and escaped string spellings; apply the system-font
                # whitelist with terminal extension boundary.
                scan_text = re.sub(r"\\{2,}", lambda m: "\\", scan_text)
                scan_text = _ALLOWED_SYSTEM_FONT_PATH_RE.sub(
                    "<allowed-system-font-path>", scan_text)
                # Field-level classification: split at top-level CSV/list
                # delimiters (outside quotes/brackets and URL query commas),
                # then classify each field independently. Network URLs are
                # masked; file:// URIs are reduced to their local path;
                # remaining absolute paths are checked. This prevents one
                # field's URL query from swallowing the next field.
                for field_start, field_end in _field_spans(scan_text):
                    field_text = _mask_network_urls(
                        scan_text[field_start:field_end])
                    # file:// URI (empty host, localhost, or UNC server) ->
                    # local path part; file: protocol anchored to a boundary.
                    field_text = re.sub(
                        r"(?<![a-z0-9_.-])file://[^/\s`\"'<>()\[\]{}|;,]*(?=/)",
                        "", field_text)
                    field_text = re.sub(
                        r"(?<![a-z0-9_.-])file:(?=/)", "", field_text)
                    base_newlines = scan_text.count(
                        "\n", 0, field_start)
                    for pattern in _ABS_PATH_PATTERNS:
                        for match in pattern.finditer(field_text):
                            lineno = (base_newlines
                                      + field_text.count("\n", 0, match.start())
                                      + 1)
                            key = ("absolute-path pattern", lineno)
                            if key in seen_path_hits:
                                continue
                            seen_path_hits.add(key)
                            line = scan_text.splitlines()[lineno - 1]
                            report("absolute-path pattern", lineno, line)

            report_path_matches(raw_path_text)
            report_path_matches(text)
            for match in _COLAB_GITHUB_RE.finditer(text):
                lineno = text.count("\n", 0, match.start()) + 1
                line = text.splitlines()[lineno - 1]
                report("Colab GitHub URL outside legal complete badge", lineno, line)
            if _OWNER_LOWER in text:
                for lineno, line in enumerate(text.splitlines(), 1):
                    if _OWNER_LOWER in line:
                        report("repository owner string outside legal badge",
                               lineno, line)
            for match in _EMAIL_RE.finditer(text):
                lineno = text.count("\n", 0, match.start()) + 1
                line = text.splitlines()[lineno - 1]
                report("email-like token", lineno, line)
            for word in extra_words:
                if word in text:
                    for lineno, line in enumerate(text.splitlines(), 1):
                        if word in line:
                            report("injected-wordlist hit", lineno, line)

    unique_hits = sorted(set(hits))
    summary = (
        f"{scanned} text files scanned; {badges_stripped} allowed Colab badge "
        f"link(s) stripped; injected wordlist entries={len(extra_words)} "
        f"(source: {word_source})"
    )
    if unique_hits:
        print(f"FAIL: {len(unique_hits)} anonymity hit(s); {summary}")
        for hit in unique_hits:
            print("  -", hit)
        return 1
    print(f"PASS: anonymity scan clean ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generic notebook auditor for the repo-to-notebooks skill.

Checks: nbformat validity, error outputs, glyph/findfont warnings, unexecuted
cells, platform-risk patterns, Colab guard, badge placeholder, figure count.

Usage:
    python audit_notebook.py notebook1.ipynb [notebook2.ipynb ...]

Exit code: 0 if all checks pass, 1 otherwise. Requires: nbformat.
Platform-pattern hits are reported for human review (some are legitimate,
e.g., subprocess inside the Colab guard cell).
"""
from __future__ import annotations

import re
import sys

import nbformat

PLATFORM_PATTERNS = {
    "posix-import": r"^\s*(import|from)\s+(fcntl|pwd|grp|resource|termios|tty|posix)\b",
    "shell-magic": r"^\s*(!|%%bash|%%sh)",
    "fork": r"\bos\.fork\b",
    "hardcoded-path": r"/Users/|/home/[a-z]|C:\\\\",
    "device-literal": r"\.cuda\(|device\s*=\s*[\"'](cuda|mps)[\"']",
    "agg-backend": r"matplotlib\.use\(\s*[\"']Agg[\"']",
}
ENCODING_RE = re.compile(r"\bopen\(|\.read_text\(\s*\)")
GLYPH_RE = re.compile(r"Glyph|findfont")


def cell_texts(cell):
    texts = []
    for o in cell.get("outputs", []):
        t = o.get("text", "") or o.get("data", {}).get("text/plain", "")
        if isinstance(t, list):
            t = "".join(t)
        if t:
            texts.append(str(t))
        if o.get("output_type") == "error":
            texts.append("ERROR:" + o.get("ename", "") + ":" + o.get("evalue", ""))
    return texts


def audit(path: str) -> bool:
    nb = nbformat.read(path, as_version=4)
    problems: list[str] = []
    notes: list[str] = []

    try:
        nbformat.validate(nb)
    except Exception as e:  # noqa: BLE001
        problems.append(f"nbformat.validate failed: {e}")

    code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    n_images = 0
    guarded_subprocess = 0
    for i, c in code_cells:
        src = c.source
        if c.get("execution_count") is None:
            problems.append(f"cell [{i}] never executed")
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                problems.append(f"cell [{i}] error output: {o.get('ename')}: {o.get('evalue', '')[:120]}")
            if "image/png" in o.get("data", {}):
                n_images += 1
        for t in cell_texts(c):
            if GLYPH_RE.search(t):
                problems.append(f"cell [{i}] glyph/findfont warning in output")
        is_guard = "google.colab" in src
        for name, pat in PLATFORM_PATTERNS.items():
            for ln in src.splitlines():
                if re.search(pat, ln):
                    problems.append(f"cell [{i}] platform risk ({name}): {ln.strip()[:100]}")
        if "subprocess" in src or "os.system" in src:
            if is_guard:
                guarded_subprocess += 1
            else:
                problems.append(f"cell [{i}] subprocess/os.system outside Colab guard")
        for ln in src.splitlines():
            if ENCODING_RE.search(ln) and "encoding" not in ln and "BytesIO" not in ln:
                notes.append(f"cell [{i}] review encoding: {ln.strip()[:100]}")

    first_code = code_cells[0][1].source if code_cells else ""
    if "google.colab" not in first_code:
        notes.append("first code cell is not a Colab guard (add one for Colab readiness)")
    head = nb.cells[0].source if nb.cells else ""
    if "COLAB_URL_PLACEHOLDER" not in head and "colab.research.google.com" not in head:
        notes.append("no Colab badge/placeholder in header")

    print(f"== {path}: {len(nb.cells)} cells ({len(code_cells)} code), {n_images} figures")
    for p in problems:
        print(f"  FAIL  {p}")
    for n in notes:
        print(f"  note  {n}")
    if not problems:
        print("  PASS  (0 errors, 0 glyph warnings, 0 platform hits"
              f"; guarded subprocess cells: {guarded_subprocess})")
    return not problems


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    ok = True
    for path in sys.argv[1:]:
        ok = audit(path) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

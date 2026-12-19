#!/usr/bin/env python3
"""Bilingual parity checker for the Volume 01 notebook pair.

Checks the parity gates of examples/style-contract.md section 2:
  1. identical cell count and cell-type sequence;
  2. identical code-cell role metadata sequence;
  3. repo slices / guard / setup / style / palette / data cells byte-identical;
  4. teaching code cells AST-equal (comments ignored);
  5. LABELS catalog key structure identical (string values localized);
  6. identical heading / table / figure / equation numbering;
  7. identical printed numeric tokens and identical CHAIN 01 line;
  8. identical figure counts, no error/glyph outputs, execution counts present;
  9. unified terminology terms present in both locales.

Usage: python examples/check_parity.py
Exit code 0 if all checks pass, 1 otherwise.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent
NB_DIR = EXAMPLES / "notebooks"
ZH = NB_DIR / "01_denoise.zh.ipynb"
EN = NB_DIR / "01_denoise.en.ipynb"
IDENTICAL_ROLES = ("guard", "setup", "style", "palette", "data_payload",
                   "data", "slice", "env")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def outputs_text(cell: dict) -> list[str]:
    texts = []
    for output in cell.get("outputs", []):
        otype = output.get("output_type")
        if otype == "stream":
            t = output.get("text", "")
            if isinstance(t, list):
                t = "".join(t)
            texts.append(t)
        elif otype in ("execute_result", "display_data"):
            t = output.get("data", {}).get("text/plain", "")
            if isinstance(t, list):
                t = "".join(t)
            if t:
                texts.append(t)
    return texts


def numeric_tokens(cells: list[dict], skip_prefix: str = "[env]") -> list[str]:
    tokens = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        for text in outputs_text(cell):
            for line in text.splitlines():
                if line.strip().startswith(skip_prefix):
                    continue
                tokens.extend(re.findall(
                    r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", line))
    return tokens


def chain_lines(cells: list[dict]) -> list[str]:
    lines = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        for text in outputs_text(cell):
            for line in text.splitlines():
                if line.startswith("CHAIN "):
                    lines.append(line.strip())
    return lines


def markdown_numbers(cells: list[dict]) -> dict:
    headings, equations, tables, figures = [], [], [], []
    for cell in cells:
        if cell.get("cell_type") != "markdown":
            continue
        text = cell_source(cell)
        headings.extend(re.findall(r"^#{2,3}\s+(\d+(?:\.\d+)?)\b", text, flags=re.M))
        equations.extend(re.findall(r"\\tag\{(\d+)\}", text))
        tables.extend(re.findall(r"(?:Table|表)\s*(\d+\.\d+)", text))
        figures.extend(re.findall(r"(?:Figure|图)\s*(\d+\.\d+)", text))
    return {
        "headings": headings,
        "equations": equations,
        "tables": sorted(tables),
        "figures": sorted(figures),
    }


def catalog_value(src: str):
    return ast.literal_eval(ast.parse(src).body[0].value)


def main() -> int:
    problems: list[str] = []
    if not ZH.exists() or not EN.exists():
        print("FAIL: bilingual pair not found")
        return 1
    zh, en = load(ZH), load(EN)
    zc, ec = zh["cells"], en["cells"]

    # 1. structure
    if len(zc) != len(ec):
        problems.append(f"cell count differs: zh={len(zc)} en={len(ec)}")
    if [c["cell_type"] for c in zc] != [c["cell_type"] for c in ec]:
        problems.append("cell type sequence differs")

    # 2. role metadata
    def roles(cells):
        out = []
        for c in cells:
            if c.get("cell_type") == "code":
                out.append(c.get("metadata", {}).get("r2n", {}).get("role"))
        return out

    if roles(zc) != roles(ec):
        problems.append(f"code role sequence differs: {roles(zc)} vs {roles(ec)}")

    # 3-5. per-cell source checks
    image_counts = {"zh": 0, "en": 0}
    for idx, (zc_cell, ec_cell) in enumerate(zip(zc, ec)):
        if zc_cell["cell_type"] != ec_cell["cell_type"]:
            continue
        if zc_cell["cell_type"] != "code":
            continue
        zsrc, esrc = cell_source(zc_cell), cell_source(ec_cell)
        role = zc_cell.get("metadata", {}).get("r2n", {}).get("role")
        if role in IDENTICAL_ROLES:
            if zsrc != esrc:
                problems.append(f"cell {idx} role={role} is not byte-identical")
        elif role == "catalog":
            try:
                zv, ev = catalog_value(zsrc), catalog_value(esrc)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"cell {idx} catalog cannot be parsed: {exc}")
            else:
                if set(zv) != set(ev):
                    problems.append(f"cell {idx} catalog keys differ")
                for key in zv:
                    if type(zv[key]) is not type(ev.get(key)):
                        problems.append(f"cell {idx} catalog type mismatch at {key}")
                    elif isinstance(zv[key], list) and len(zv[key]) != len(ev[key]):
                        problems.append(f"cell {idx} catalog list length mismatch at {key}")
        elif role == "teaching":
            try:
                zd = ast.dump(ast.parse(zsrc), include_attributes=False)
                ed = ast.dump(ast.parse(esrc), include_attributes=False)
            except SyntaxError as exc:
                problems.append(f"cell {idx} teaching cell syntax error: {exc}")
            else:
                if zd != ed:
                    problems.append(f"cell {idx} teaching cell AST differs")
        for out in zc_cell.get("outputs", []):
            if "image/png" in out.get("data", {}):
                image_counts["zh"] += 1
        for out in ec_cell.get("outputs", []):
            if "image/png" in out.get("data", {}):
                image_counts["en"] += 1

    # 6. numbering
    znum, enum = markdown_numbers(zc), markdown_numbers(ec)
    for key in znum:
        if znum[key] != enum[key]:
            problems.append(f"markdown numbering differs for {key}: "
                            f"{znum[key]} vs {enum[key]}")

    # 7. numeric tokens and CHAIN line
    if numeric_tokens(zc) != numeric_tokens(ec):
        problems.append("printed numeric token sequences differ across locales")
    zchain, echain = chain_lines(zc), chain_lines(ec)
    if len(zchain) != 1 or zchain != echain:
        problems.append(f"CHAIN lines differ or missing: zh={zchain} en={echain}")
    if image_counts["zh"] != image_counts["en"] or image_counts["zh"] != 2:
        problems.append(f"figure counts differ or unexpected: {image_counts}")

    # 8. execution / errors / glyph warnings
    for label, cells in (("zh", zc), ("en", ec)):
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            if cell.get("execution_count") is None:
                problems.append(f"{label} cell {idx} not executed")
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    problems.append(f"{label} cell {idx} error output")
            for text in outputs_text(cell):
                if "Glyph" in text or "findfont" in text:
                    problems.append(f"{label} cell {idx} glyph/findfont warning")

    # 9. terminology presence and markdown text sanity
    zh_md = "\n".join(cell_source(c) for c in zc if c["cell_type"] == "markdown")
    en_md = "\n".join(cell_source(c) for c in ec if c["cell_type"] == "markdown")
    for label, md_text in (("zh", zh_md), ("en", en_md)):
        if "{{" in md_text:
            problems.append(f"{label} markdown contains doubled opening braces {{{{")
        bad_ctrl = [hex(ord(ch)) for ch in md_text if ord(ch) < 32 and ch not in "\n\t"]
        if bad_ctrl:
            problems.append(f"{label} markdown contains control characters: {bad_ctrl[:5]}")
        if "$x_{\\mathrm{pad}$" in md_text:
            problems.append(f"{label} markdown contains malformed x_pad math")
        if "$x_{\\mathrm{pad}}$" not in md_text:
            problems.append(f"{label} markdown missing valid x_pad math")
    zh_terms = ["去噪", "移动平均", "Savitzky–Golay", "小波软阈值", "信噪比",
                "循环平移", "库默认执行路径", "研究执行路径", "受控变体",
                "需显式开启", "链式片段", "诊断实验"]
    en_terms = ["denoising", "moving average", "Savitzky–Golay",
                "wavelet soft-thresholding", "SNR", "cycle spinning",
                "library default execution path", "research execution path",
                "controlled variant", "opt-in experimental", "chain excerpt",
                "diagnostic"]
    for term in zh_terms:
        if term not in zh_md:
            problems.append(f"zh terminology missing: {term}")
    for term in en_terms:
        if term not in en_md:
            problems.append(f"en terminology missing: {term}")
    # First-occurrence English pair check: ignore markdown heading lines so
    # the bilingual title does not count as first narrative use; after the
    # first Chinese term occurrence, an English pair must follow immediately
    # (parenthesis/space/comma-suffix variants allowed).
    zh_body = "\n".join(
        line for line in zh_md.splitlines()
        if not line.lstrip().startswith("#"))
    first_use_pairs = [
        ("去噪", r"denoising"),
        ("移动平均", r"moving average"),
        ("小波软阈值", r"wavelet soft[- ]thresholding"),
        ("信噪比", r"signal[- ]to[- ]noise ratio(?:\s*,\s*SNR)?|SNR"),
        ("循环平移", r"cycle spinning"),
        ("库默认执行路径", r"library default execution path"),
        ("研究执行路径", r"research execution path"),
        ("受控变体", r"controlled variant"),
        ("需显式开启的实验特性", r"opt-in experimental features?"),
        ("链式片段", r"chain excerpt"),
        ("诊断实验", r"diagnostic experiments?"),
        ("函数默认参数", r"function-default parameters"),
        ("历史层级", r"historical tiers"),
    ]
    for zh_term, en_pattern in first_use_pairs:
        pos = zh_body.find(zh_term)
        if pos < 0:
            problems.append(f"zh term missing for first-use check: {zh_term}")
            continue
        tail = zh_body[pos + len(zh_term):pos + len(zh_term) + 160]
        en_re = (r"\s*[（(]\s*(?:" + en_pattern
                 + r")(?:\s*[，,][^）)]*)?\s*[）)]")
        if re.match(en_re, tail, flags=re.IGNORECASE) is None:
            problems.append(
                f"zh first-use English pair not immediately after {zh_term!r}: {tail[:80]!r}")

    if problems:
        print(f"FAIL: {len(problems)} parity problem(s)")
        for problem in problems:
            print("  -", problem)
        return 1
    print(f"PASS: bilingual parity ({len(zc)} cells, {image_counts['zh']} figures, "
          f"roles={len(roles(zc))} code cells)")
    print(f"  numbering: headings={len(znum['headings'])}, equations={len(znum['equations'])}, "
          f"tables={len(znum['tables'])}, figures={len(znum['figures'])}")
    print(f"  CHAIN line: {zchain[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

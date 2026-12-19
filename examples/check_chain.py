#!/usr/bin/env python3
"""Chain consistency checker across saved notebooks 00, 01 (zh/en), 02, 03.

Parses the standardized CHAIN lines from saved cell outputs and asserts:
  - the common window `[7.0,9.0)s` and `n_samples=2000` where present;
  - every field of the module-volume CHAIN field lists is present in CHAIN 00
    and equal to the corresponding module value;
  - 01 zh/en CHAIN lines are identical;
  - cross-relations (detections_s == times_s, n_detected/n_events agree),
    plus the overview's internal [frozen_check] and [cross_volume] markers.

Usage: python examples/check_chain.py
Exit code 0 if all checks pass, 1 otherwise.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent
NB_DIR = EXAMPLES / "notebooks"
FILES = ["00_overview.ipynb", "01_denoise.zh.ipynb", "01_denoise.en.ipynb",
         "02_detect.ipynb", "03_classify.ipynb"]
COMMON_WINDOW = "[7.0,9.0)s"
FIELDS_01 = ["window", "n_samples", "method", "snr_noisy_db",
             "snr_denoised_db", "snr_improvement_db"]
FIELDS_02 = ["window", "tier", "threshold_source", "threshold", "n_truth",
             "n_detected", "tp", "fp", "fn", "precision", "recall", "f1",
             "detections_s", "truth_s"]
FIELDS_03 = ["window", "n_events", "times_s", "true_labels", "pred_labels",
             "accuracy"]
FIELDS_00 = []
for _f in FIELDS_01 + FIELDS_02 + FIELDS_03:
    if _f not in FIELDS_00:
        FIELDS_00.append(_f)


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


def get_chain_line(path: Path, prefix: str) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    found = []
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        for text in outputs_text(cell):
            for line in text.splitlines():
                if line.startswith(prefix):
                    found.append(line.strip())
    assert len(found) == 1, f"{path.name}: expected one {prefix!r} line, got {found}"
    return found[0]


def parse_chain(line: str) -> dict:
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


def main() -> int:
    missing = [name for name in FILES if not (NB_DIR / name).exists()]
    if missing:
        print("FAIL: missing notebooks:", missing)
        return 1
    try:
        chains = {
            "00": parse_chain(get_chain_line(NB_DIR / "00_overview.ipynb", "CHAIN 00 chain")),
            "01_en": parse_chain(get_chain_line(NB_DIR / "01_denoise.en.ipynb", "CHAIN 01 denoise")),
            "01_zh": parse_chain(get_chain_line(NB_DIR / "01_denoise.zh.ipynb", "CHAIN 01 denoise")),
            "02": parse_chain(get_chain_line(NB_DIR / "02_detect.ipynb", "CHAIN 02 detect")),
            "03": parse_chain(get_chain_line(NB_DIR / "03_classify.ipynb", "CHAIN 03 classify")),
        }
    except ValueError as exc:
        print(f"FAIL: {exc}")
        return 1
    problems: list[str] = []
    for name, fields in (("00", FIELDS_00), ("01_en", FIELDS_01), ("01_zh", FIELDS_01),
                         ("02", FIELDS_02), ("03", FIELDS_03)):
        missing_fields = [f for f in fields if f not in chains[name]]
        extra_fields = [f for f in chains[name] if f not in fields]
        if missing_fields:
            problems.append(f"{name} missing CHAIN fields: {missing_fields}")
        if extra_fields:
            problems.append(f"{name} unexpected CHAIN fields: {extra_fields}")

    # Locale parity for Volume 01
    if chains["01_en"] != chains["01_zh"]:
        problems.append("01 CHAIN line differs across locales")

    # Common window check across all volumes
    for name in ("00", "01_en", "01_zh", "02", "03"):
        if chains[name].get("window") != COMMON_WINDOW:
            problems.append(f"{name} window {chains[name].get('window')!r} != {COMMON_WINDOW!r}")
    for name in ("00", "01_en", "01_zh"):
        if chains[name].get("n_samples") != "2000":
            problems.append(f"{name} n_samples {chains[name].get('n_samples')!r} != '2000'")

    # Field-by-field equality of CHAIN 00 with each module volume
    def compare(source: str, target: str, fields: list[str]) -> None:
        for field in fields:
            a, b = chains[source].get(field), chains[target].get(field)
            if a is None or b is None:
                problems.append(f"{field} missing: {source}={a!r} {target}={b!r}")
            elif a != b:
                problems.append(f"{field} mismatch: {source}={a!r} {target}={b!r}")

    compare("00", "01_en", FIELDS_01)
    compare("00", "02", FIELDS_02)
    compare("00", "03", FIELDS_03)

    # Cross-relations and structural sanity of list-like fields
    if chains["02"].get("detections_s") != chains["03"].get("times_s"):
        problems.append("02 detections_s != 03 times_s")
    if not (chains["00"].get("n_detected") == chains["02"].get("n_detected")
            == chains["03"].get("n_events") == chains["00"].get("n_events") == "2"):
        problems.append("n_detected / n_events relation failed")
    if chains["00"].get("n_truth") != chains["02"].get("n_truth") or chains["00"].get("n_truth") != "2":
        problems.append("n_truth relation failed")
    for key in ("detections_s", "times_s"):
        val = chains["00"].get(key, "")
        if not (val.startswith("[") and val.endswith("]") and val.count(",") == 1):
            problems.append(f"unexpected list format for {key}: {val!r}")
    for key in ("truth_s",):
        val = chains["00"].get(key, "")
        if not (val.startswith("[") and val.endswith("]") and val.count(",") == 1):
            problems.append(f"unexpected list format for {key}: {val!r}")
    if chains["00"].get("true_labels") != "['B', 'A']" or chains["00"].get("pred_labels") != "['B', 'A']":
        problems.append("unexpected class labels in CHAIN 00")

    # Overview internal verification markers
    nb00 = json.loads((NB_DIR / "00_overview.ipynb").read_text(encoding="utf-8"))
    text00 = "\n".join(text for cell in nb00["cells"] if cell.get("cell_type") == "code"
                       for text in outputs_text(cell))
    for marker in ("[frozen_check] frozen_expectations_consistent=True",
                   "[cross_volume] common_window=[7.0,9.0)s cross_volume_chain_match=True"):
        if marker not in text00:
            problems.append(f"overview missing marker: {marker}")
    for name, fields in (("01", FIELDS_01), ("02", FIELDS_02), ("03", FIELDS_03)):
        marker = f"[cross_volume] compared_fields_{name}=" + ",".join(fields)
        if marker not in text00:
            problems.append(f"overview missing marker: {marker}")

    if problems:
        print(f"FAIL: {len(problems)} chain problem(s)")
        for problem in problems:
            print("  -", problem)
        return 1
    print("PASS: chain lines agree across 00 / 01 (zh+en) / 02 / 03 "
          f"(common window {COMMON_WINDOW}; {len(FIELDS_00)} fields in CHAIN 00)")
    for name in ("00", "01_en", "01_zh", "02", "03"):
        print(f"  {name}: {chains[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

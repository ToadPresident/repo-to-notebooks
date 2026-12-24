#!/usr/bin/env python3
"""Run all saved-example checks without executing notebook code."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "00_overview.ipynb", "01_denoise.zh.ipynb", "01_denoise.en.ipynb",
    "02_detect.ipynb", "03_classify.ipynb",
}


def main() -> int:
    notebooks = sorted((ROOT / "examples/notebooks").glob("*.ipynb"))
    missing = REQUIRED - {path.name for path in notebooks if path.is_file()}
    if missing:
        print(f"Missing saved notebooks: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    checks = [
        ["scripts/audit_notebook.py", *[str(path.relative_to(ROOT)) for path in notebooks]],
        ["examples/check_parity.py"],
        ["examples/check_chain.py"],
        ["examples/check_anonymity.py"],
    ]
    failed = []
    for command in checks:
        print(f"\n== {command[0]}", flush=True)
        result = subprocess.run([sys.executable, *command], cwd=ROOT)
        if result.returncode:
            failed.append(command[0])
    if failed:
        print(f"Failed checks: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"PASS: {len(notebooks)} saved notebooks, parity, chain and anonymity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

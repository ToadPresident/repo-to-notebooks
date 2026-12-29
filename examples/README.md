# repo-to-notebooks — multi-volume demonstration suite (`toyreg`)

This directory contains a complete, fully synthetic and anonymous demonstration of the **Suite** workflow (overview + 3 module volumes, including a `zh`/`en` bilingual pair). The toy repository `toyreg` processes a deterministic 12 s synthetic signal (1 kHz, multi-sine baseline + Gaussian noise + 16 burst events) with pure NumPy/SciPy/Matplotlib.

> **数据范围警告 / Data-scope warning.** All data are synthetic and generated from one fixed seed (`20261219`); all numbers are exploratory synthetic evidence, not measurements on real recordings. Full-record metrics and chain-excerpt `[7.0, 9.0)` s metrics are separate protocols and must never be merged. Classification accuracy is conditional on each tier's matched detections and is not an end-to-end accuracy.

## Notebooks (open directly in Colab)

| Volume | Role | Preview | Colab |
|---|---|---|---|
| `00_overview.ipynb` | End-to-end live chain + T0–T2 matrix | [Notebook](notebooks/00_overview.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/00_overview.ipynb) |
| `01_denoise.en.ipynb` | Bilingual pair: denoising (English) | [Notebook](notebooks/01_denoise.en.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/01_denoise.en.ipynb) |
| `01_denoise.zh.ipynb` | Bilingual pair: 去噪（中文） | [讲义](notebooks/01_denoise.zh.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/01_denoise.zh.ipynb) |
| `02_detect.ipynb` | Event detection (fixed vs adaptive threshold) | [Notebook](notebooks/02_detect.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/02_detect.ipynb) |
| `03_classify.ipynb` | Event classification (features + closed-form LDA) | [Notebook](notebooks/03_classify.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/03_classify.ipynb) |

## Suite structure

```text
baseline.md             Phase 1 fact baseline (file:line evidence, two calibers, stale-docstring erratum)
style-contract.md       Phase 2 academic style contract (numbering, Okabe-Ito palette, verified DOIs)
toyrepo/                Synthetic signal-processing package + frozen manifest/results
builders/               Reproducible builders (build_01..03, then build_00_overview last)
notebooks/              Executed, Colab-ready notebooks
check_parity.py         Bilingual parity gates (structure, verbatim slices, AST, numbers)
check_chain.py          Cross-volume CHAIN consistency across 00 / 01 / 02 / 03
check_anonymity.py      Path, email, badge-allowlist, and optional private wordlist scanner
```

## Verify and regenerate

Tested environment for exact saved-output replay: Python 3.11.15, NumPy 2.2.6, SciPy 1.17.1, Matplotlib 3.11.2, nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.4.0 (macOS CPU).

```bash
# Fast structural, parity, chain, and anonymity checks (run in CI on all 3 OSes):
python scripts/audit_notebook.py examples/notebooks/*.ipynb
python examples/check_parity.py
python examples/check_chain.py
python examples/check_anonymity.py

# Full clean-room replay in the recorded environment (legacy suite without claims.py bindings):
python scripts/verify_notebooks.py --cold --strict-images examples/notebooks/*.ipynb

# Full rebuild from toyrepo (must run build_00_overview.py last):
python examples/toyrepo/experiments/run_frozen.py
python examples/builders/build_01_denoise.py
python examples/builders/build_02_detect.py
python examples/builders/build_03_classify.py
python examples/builders/build_00_overview.py
```

## Verification boundaries

- **Automated gates**: all five notebooks pass `audit_notebook.py` (0 FAIL), `check_parity.py`, `check_chain.py`, and `check_anonymity.py`. `build_00_overview.py` extracts function slices from the finalized module notebooks via AST and verifies cross-volume `CHAIN` lines on `[7.0, 9.0)` s.
- **Platform boundary**: full rebuild and exact PNG replay were tested on macOS (Python 3.11.15, CPU). Windows, Linux, and Colab are covered by static audit (0 hits), portable patterns, and per-OS setup instructions rather than on-device full rebuilds.
- **Historical note**: this suite predates v1.4's `claims.py` computed-Markdown bindings (it uses its own builder-side rendered-table registry instead). For the newer lightweight pattern, see [gallery/](../gallery/README.md).

<details>
<summary>Archive: 16-round independent review &amp; targeted mutation checks (v1.0–v1.2 cost lesson)</summary>

During early development, this synthetic suite went through 16 independent Codex review rounds (C1–C4 closed in round 2; later rounds added builder-side pre-render snapshot isolation, exact contract-constant precision checks, unit/suffix checks on 79 bound table positions, `assert_same_shape`/`assert_close_sequence` length-first helpers, and normalized JSON/URL/path anonymity scanning).

That experience directly motivated the **bounded review discipline** in [references/suite.md](../references/suite.md#phase-5--rigor-gates-independent-review) (finite acceptance battery up front, ≤ 3 rounds, core correctness vs declared-scope triage): chasing arbitrary natural-language and formatting edge cases past a finite battery yields diminishing returns. All listed checks are targeted regression gates for the recorded categories, not an adversarial-completeness guarantee.

</details>

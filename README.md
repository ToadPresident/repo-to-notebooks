# repo-to-notebooks

An agent skill that turns a research/code repository into a **suite of self-contained, rigorously verified, cross-platform Jupyter notebooks** — one thin end-to-end overview plus one volume per method module — ready for team sharing and Colab.

Works with any SKILL.md-compatible agent (OpenCode, Claude Code, etc.), or follow it manually as a process checklist. Single-executor workflow: no multi-agent infrastructure required.

## What it produces

Every volume:

- 📖 **opens with saved outputs** — readable without running anything;
- 🔌 **re-runs offline** on macOS / Windows / Linux / Colab (source slices + data embedded);
- 🎓 **academic narrative**: problem → formalization → code → experiments → ablation → limitations → real references → reproducibility appendix;
- 🔢 **verified numbers**: recomputed from embedded data, cohort/tolerance/protocol-labeled, build-time assertions make drift fail loudly;
- 🌏 **language modes**: `zh`, `en`, or `both` — bilingual pairs share one truth (code/data/numbers) with two native-register narratives, gated by AST/structure/numerical parity;
- 🎨 **publication figures**: colorblind-safe palette, cross-platform CJK font chain, units, numbered captions, zero glyph warnings;
- ☁️ **Colab-ready**: guarded setup cell, badge placeholders, minutes-long Run-All on CPU.

## Example suite (fully anonymized)

[`examples/`](examples/) is a complete worked example: a tiny synthetic signal-processing repo (`toyrepo`) turned into a 5-notebook suite by following the skill end-to-end — including the fact baseline, style contract, builder scripts, and **16 rounds of independent adversarial review** with reproducible mutation evidence. All data is synthetic; no real project information.

| Volume | Topic | Open in Colab |
|---|---|---|
| 00 | End-to-end overview (chain demo + navigation) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/00_overview.ipynb) |
| 01 (zh) | Denoising — 中文 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/01_denoise.zh.ipynb) |
| 01 (en) | Denoising — English (bilingual pair) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/01_denoise.en.ipynb) |
| 02 | Event detection | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/02_detect.ipynb) |
| 03 | Event classification | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/03_classify.ipynb) |

Run `python scripts/check_examples.py` with `nbformat` installed to audit the five saved notebooks and check bilingual parity, cross-volume consistency and anonymity. The command reads saved outputs without running cells. See [the example guide](examples/README.md#regenerating-the-suite) for the separate rebuild procedure and [the platform guide](references/cross-platform.md#1-static-platform-audit-every-code-cell--builder) for static audit limits.

## The workflow (7 gated phases)

```
0 Decomposition      → how many notebooks, one question each, materials discipline
1 Fact baseline      → every fact with file:line evidence; numbers recomputed;
                       library defaults ≠ research configs; tier matrix from metadata
2 Style contract     → skeleton, register, notation, citation-integrity protocol
3 Build volumes      → builder scripts: verbatim slices, embedded data, assertions
4 Overview           → true end-to-end consumption, claims ≤ evidence scope
5 Rigor review       → independent pass: numbers, claims, citations, equations, figures
6 Platform + Colab   → static audit, CPU default + optional accelerator, font chain
7 Package & publish  → README, hash manifest, Drive/GitHub/gist, badge backfill
```

## Hard rules (distilled from real failures)

1. Claims must not exceed evidence scope (name the compared fields; arrows match real data flow).
2. Code is truth; stale docstrings get prose errata, never silent slice edits.
3. Citations verified against primary sources — plausible titles can be hallucinations.
4. Library defaults ≠ research/experimental configs; label both calibers.
5. Numbers from different sources/cohorts/tasks are never merged.
6. Generated notebooks are never hand-edited; manual additions sync back to the builder.
7. Backup before rewrite; every change rollback-able.
8. Verification boundaries stated honestly (tested where, audited elsewhere).
9. Bounded review: finite acceptance battery up front, ≤3 review rounds, light review effort (not max/persistent). Fix core-correctness findings; document declared-scope edges as limitations rather than chasing them. Claims come from verified scope, not aspiration.

## Install

Copy or clone this directory into your agent's skills location, e.g.:

```bash
git clone https://github.com/ToadPresident/repo-to-notebooks ~/.config/opencode/skills/repo-to-notebooks
# or for Claude Code: ~/.claude/skills/repo-to-notebooks
```

The skill triggers on requests like "document our repo's methods as notebooks", "polish these research notebooks", "make a bilingual notebook series for Colab".

## Contents

```
SKILL.md                      # entry point: 7 phases + hard rules
references/
  baseline-template.md        # fact-baseline structure and method rules
  style-guide.md              # academic skeleton, register, citation protocol
  builder-pattern.md          # builder skeleton, slice checks, assertions
  overview-notebook.md        # chain-demo design and claim discipline
  rigor-checklist.md          # independent review checklist
  cross-platform.md           # platform audit, fonts, Colab, figure spec
  bilingual.md                # zh/en pair construction and parity gates
scripts/
  audit_notebook.py           # generic auditor (errors/glyphs/platform patterns)
  check_examples.py           # saved notebook audits and three example checks
assets/
  plot_style.py               # embeddable publication-style helper
examples/                     # fully anonymized worked example (toyrepo → 5 notebooks)
  toyrepo/  builders/  notebooks/  baseline.md  style-contract.md  check_*.py
```

## Positioning & related work

This skill owns the **repo → verified suite** layer: decomposition, fact baseline, chain overview, bilingual parity, rigor gates, platform/Colab. It composes with single-notebook skills (e.g. `openai/skills@jupyter-notebook`), figure skills (`figures4papers`), academic suites (nature-skills, RE-paper-writing, phd-skills), and publishing engines (Jupyter Book, Quarto). Full map: `references/interop.md`.

## License

MIT

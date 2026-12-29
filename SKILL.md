---
name: repo-to-notebooks
description: "Turn any code or research repository into an interactive, Colab-ready Jupyter lesson or reproducible multi-notebook course. Use when teaching an algorithm or codebase from source, building a paper companion, explaining a surprising behavior with runnable experiments, or shipping bilingual (zh/en) notebooks that pass clean-room replay."
license: MIT
metadata:
  version: "1.5.0"
---

# Repo to notebooks

Choose the smallest deliverable that answers the user's request. Match their language, audience, filenames, and environment constraints.

- **Quick** (default): one question, walkthrough, or first look → **one executed, Colab-ready notebook**. Skip multi-volume plans, overviews, ZIP bundles, and computed-claim boilerplate unless requested.
- **Suite**: a multi-part course, connected pipeline, or paper companion → follow the [suite workflow](references/suite.md). Build each module volume first, then integrate them in a thin `00` overview that truly passes upstream outputs downstream.
- **Review / repair**: inspect or fix existing notebooks without discarding originals. Report exact verification coverage.

## Quick lesson workflow

1. **Ground in real source.** Read the implementation and tests at the target revision—never rely on memory or docstrings alone. Cite exact `file:symbol` (and line range when clarifying non-obvious behavior). Explicitly separate **library defaults** from **example parameters**.
2. **Lead with the insight, not a code wall.** Open with a one-paragraph answer (and a Colab badge if targeting GitHub/Colab). Interleave concise explanation, small runnable cells, and interpretation. **Avoid dumping >150 lines of raw upstream source before the first result**—prefer importing the pinned library (with a guarded Colab install cell when needed) or embedding only the minimal self-contained core with upstream license notice.
3. **Add visuals where they clarify.** When comparing metrics, boundaries, or step-by-step behavior, render a clean figure (no overlapping labels; for Chinese text use the CJK font chain and glyph check in `assets/plot_style.py`). Localize figure titles, axis labels, and table headers to match the notebook's language.
4. **Verify independently + design a non-breaking exercise.** Check the central numeric result against an independent calculation, brute-force check, or upstream test—never a circular `assert f(x) == f(x)`. End with a concrete "Try it" edit whose self-check **still passes when the reader changes the suggested parameter** (use a formula/invariant check or guard the default-only assertion with `if param == default:`).
5. **Execute cleanly and verify once.** The notebook must run top-to-bottom in a fresh kernel and an empty working directory (zero reliance on a local checkout). Run the shared verifier before delivery, inspect saved outputs/charts, and report what was tested vs untested.

## Minimal commands

Replace `<skill>` with this skill's directory. Requires Python 3.11+ with `nbformat`, `nbclient`, and `ipykernel`. Run only trusted code.

```bash
# Execute a notebook (or Python builder) in a clean kernel and empty directory:
python <skill>/scripts/lesson.py draft.ipynb --out lesson.ipynb --force

# Or start from a reusable Python builder (plain nbformat cells work; claims are optional):
python <skill>/scripts/lesson.py --init build.py
python <skill>/scripts/lesson.py build.py --out lesson.ipynb --force

# Static portability audit + clean-room cold replay + optional image dump for visual QA:
python <skill>/scripts/verify_notebooks.py --cold --dump-images /tmp/nb_figs lesson.ipynb
```

*Note: `verify_notebooks.py` prints advisory `note` lines (non-fatal) if a notebook omits a Colab guard or badge.*

## Optional rigor add-ons (use when needed, not as default tax)

- **Computed Markdown (`claims.py`)**: for maintained lessons, bilingual pairs, or ZIP releases where prose numbers must stay mechanically bound to executed results, use `claim()` + `evidence()` and pass `--require-claims`. See [verification.md](references/verification.md#computed-markdown).
- **Bilingual (`zh` + `en`)**: share code, data, and assertions across both locales; localize prose, tables, and chart labels via `locale_cell(lang)`. See [bilingual.md](references/bilingual.md).
- **Colab & cross-platform**: put package/font setup strictly inside `if "google.colab" in sys.modules:` in the first code cell. See [cross-platform.md](references/cross-platform.md).
- **Publishing**: only push, tag, or publish externally when the user asks.

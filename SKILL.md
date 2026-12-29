---
name: repo-to-notebooks
description: "Turn any code or research repository into an interactive, Colab-ready Jupyter lesson or reproducible multi-notebook course. Use when teaching an algorithm or codebase from source, building a paper companion, explaining a surprising behavior with runnable experiments, or shipping bilingual (zh/en) notebooks that pass clean-room replay, source-citation grounding, and exercise mutation tests."
license: MIT
metadata:
  version: "1.6.2"
---

# Repo to notebooks

Choose the smallest deliverable that answers the user's request. Match their language, audience, filenames, and environment constraints.

- **Quick** (default): one question, walkthrough, or first look → **one executed, Colab-ready notebook**. Skip multi-volume plans, overviews, ZIP bundles, and computed-claim boilerplate unless requested.
- **Suite**: a multi-part course, connected pipeline, or paper companion → follow the [suite workflow](references/suite.md). Build each module volume first, then integrate them in a thin `00` overview that truly passes upstream outputs downstream.
- **Review / repair**: inspect or fix existing notebooks without discarding originals. Report exact verification coverage.

## Quick lesson workflow

1. **Scout the real source first.** Run `scripts/scout.py` on the repo (or `--module <pkg>`) to get exact `file:start-end` ranges, verbatim library defaults, and matching upstream tests in one call—never guess defaults or line numbers. Read the actual function body and branch guards (e.g. size thresholds) before attributing behavior in prose, cite exact `` `symbol` (`file.py:line`) `` or `file.py:symbol`, and separate **library defaults** from **example parameters**.
2. **Lead with the insight, not a code wall.** Open with a one-paragraph answer (and a Colab badge if targeting GitHub/Colab). Interleave concise explanation, small runnable cells, and interpretation. **Avoid dumping >150 lines of raw upstream source before the first result**—prefer importing the pinned library (with a guarded Colab install cell when needed) or embedding only the minimal self-contained core with upstream license notice.
3. **Add visuals that honestly match your prose.** When comparing metrics, scales, or step-by-step behavior, render a clean figure (no overlapping labels; match axis limits when comparing scales/shapes across panels, and double-check caption wording against actual `color`/`linestyle` arguments). Localize figure titles, axis labels, and table headers to match the notebook's language. For Chinese figures, use `assets/plot_style.py`—never assert fonts at top level before core computation cells, and whenever a CJK notebook enforces `assert_no_glyph_warnings()`, declare the system CJK font prerequisite (e.g. `fonts-noto-cjk` on Linux) in the environment/dependency section.
4. **Verify independently + prove the exercise survives edits.** Check central numbers, deltas, and any "always / iff / invariant" prose claims in code (avoid mental arithmetic or unverified generalizations)—never a circular `assert f(x) == f(x)`. Mark the "Try it" cell with `exercise(src, try_values=[...])` (or `metadata.r2n = {"role": "exercise", "try": [{"param": alt_value}]}`) and write invariant or conditional self-checks so changing the suggested parameter **passes cleanly instead of crashing on a hardcoded default assertion**.
5. **Execute cleanly and verify in one pass.** The notebook must run top-to-bottom in a fresh kernel and an empty working directory (zero reliance on a local checkout, zero unexpected `stderr` warnings). Run `verify_notebooks.py` (which audits portability, unexpected `stderr`, CJK font disclosure, and third-party import / prose contradictions, replays cold, tests declared exercise mutations, and verifies `.py` citations against `--repo`/`--module`), inspect dumped charts visually, and report tested vs untested environments.

## Minimal commands

Replace `<skill>` with this skill's directory. Requires Python 3.11+ with `nbformat`, `nbclient`, and `ipykernel`. Run only trusted code.

```bash
# 1. Inspect exact line ranges, library defaults (incl. __init__), and upstream tests:
python <skill>/scripts/scout.py <repo> --symbol MyClass
# Or for an installed library:
python <skill>/scripts/scout.py --module sklearn.preprocessing._data --symbol StandardScaler

# 2. Execute a notebook or Python builder cleanly (claims are optional):
python <skill>/scripts/lesson.py build.py --out lesson.ipynb --force
# Or pass an existing .ipynb directly:
python <skill>/scripts/lesson.py draft.ipynb --out lesson.ipynb --force

# 3. Verify portability, dependency declarations, cold replay, full-notebook exercise mutations, and source citations:
python <skill>/scripts/verify_notebooks.py --cold --repo <repo> --require-sources --dump-images /tmp/nb_figs lesson.ipynb
```

*Note: `verify_notebooks.py` prints advisory `note` lines (non-fatal) if a notebook omits a Colab guard or badge; it fails on unexpected `stderr` warnings, top-level pre-plot font assertions, undeclared CJK font gates, prose claiming an unconditionally imported package is optional, and third-party import mismatches against `metadata.r2n_deps` or `--declared-deps`.*

## Optional rigor add-ons (use when needed, not as default tax)

- **Computed Markdown (`claims.py`)**: for maintained lessons, bilingual pairs, or ZIP releases where prose numbers must stay mechanically bound to executed results, use `claim()` + `evidence()` and pass `--require-claims`. See [verification.md](references/verification.md#computed-markdown).
- **Bilingual (`zh` + `en`)**: share code, data, assertions, and exercise mutations across both locales; localize prose, tables, and chart labels via `locale_cell(lang)`. See [bilingual.md](references/bilingual.md).
- **Colab & cross-platform**: put package/font setup strictly inside `if "google.colab" in sys.modules:` in the first code cell. See [cross-platform.md](references/cross-platform.md).
- **Publishing**: only push, tag, or publish externally when the user asks.

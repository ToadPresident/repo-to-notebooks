# repo-to-notebooks

[![Notebook regression](https://github.com/ToadPresident/repo-to-notebooks/actions/workflows/verify.yml/badge.svg)](https://github.com/ToadPresident/repo-to-notebooks/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Turn any code or research repository into interactive, Colab-ready Jupyter lessons—grounded in real source, executed in a clean room, and verified against drift.**

Works as an agent skill for Claude Code, Codex, OpenCode, and any `SKILL.md`-compatible coding agent—or as a standalone Python verification CLI.

---

## See what it builds (real repositories, click to run in Colab)

**Example 1 — `karpathy/micrograd`:** *Why did one gradient step raise training accuracy from 50% to 81% while nearly doubling total loss (0.896 → 1.724)?* Accuracy only checks the sign, while hinge loss penalizes margin errors—a handful of hard outliers spiked to loss `15.6` and outweighed the 31 newly correct points.

[![Training accuracy rose from 50% to 81%, total loss nearly doubled from 0.896 to 1.724, driven by top-10 outlier hinge losses](gallery/notebooks/one-step.png)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/micrograd.en.ipynb)

| Repository & Question | English | 中文 |
|---|---|---|
| **micrograd** · Why accuracy and loss both rise in one step | [Notebook](gallery/notebooks/micrograd.en.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/micrograd.en.ipynb) | [讲义](gallery/notebooks/micrograd.zh.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/micrograd.zh.ipynb) |
| **ruptures** · A 5-point signal where PELT pruning misses the global optimum | [Notebook](gallery/notebooks/ruptures.en.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/ruptures.en.ipynb) | [讲义](gallery/notebooks/ruptures.zh.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/ruptures.zh.ipynb) |
| **packaging** · How `prereleases=True` flips version filtering in 24.2 | [Notebook](gallery/notebooks/packaging.en.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/packaging.en.ipynb) | [讲义](gallery/notebooks/packaging.zh.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/packaging.zh.ipynb) |

<details>
<summary>Preview the other two gallery figures (<code>ruptures</code> counterexample &amp; <code>packaging</code> filter matrix)</summary>

![ruptures 5-point PELT pruning counterexample](gallery/notebooks/ruptures-counterexample.png)

![packaging 24.2 prerelease filter matrix](gallery/notebooks/packaging-filter.png)

</details>

Need a full multi-volume course or paper companion? Explore the [5-notebook signal-processing suite](examples/README.md) ([open overview in Colab](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/00_overview.ipynb)) or [rebuild the gallery locally](gallery/README.md).

---

## Install in 10 seconds

Install into Claude Code, Codex, OpenCode, or Cursor via the [skills CLI](https://skills.sh/docs/cli):

```bash
npx skills add ToadPresident/repo-to-notebooks --skill repo-to-notebooks
```

Or copy this directory (containing [SKILL.md](SKILL.md)) into your agent's skills folder (`~/.claude/skills/repo-to-notebooks`, `~/.codex/skills/repo-to-notebooks`, or `~/.config/opencode/skills/repo-to-notebooks`).

### Example prompts

Open any repository you want to understand or teach, and ask your agent:

> **Quick lesson (EN):** Use `repo-to-notebooks` to explain one surprising or central behavior in this repository. Build one executed, visual, Colab-ready notebook with source citations and an exercise I can tweak.

> **单本中文讲义：** 用 `repo-to-notebooks` 把当前项目里一个核心或反直觉的机制讲清楚。给我一本已经跑过、带图、可一键在 Colab 运行的中文 Notebook，标明源码依据并留一个可改参数验证的练习。

> **Multi-volume course / paper companion:** Use `repo-to-notebooks` in **Suite** mode to turn this pipeline into a bilingual (`zh` + `en`) course: one thin `00` overview that chains the real stage outputs + one standalone notebook per module.

---

## What this skill fixes compared to a plain prompt

| Common failure in AI-generated notebooks | How `repo-to-notebooks` prevents it |
|---|---|
| **Hallucinated defaults & stale docstrings** | Grounds claims in actual `file:symbol` code and separates library defaults from example parameters |
| **Giant code walls or broken local imports** | Leads with the insight and visuals; avoids >150-line dumps before results; verifies zero dependency on local checkouts |
| **Broken "Try it" exercises** | Requires invariant or conditional self-checks so changing the suggested parameter actually runs and teaches |
| **Colab / Windows / CJK plotting glitches** | AST-checked Colab setup guard, UTF-8 encoding checks, cross-platform CJK font chain + fail-fast glyph gate (`assets/plot_style.py`) |
| **Silent drift after code or input edits** | Clean-room cold replay (`verify_notebooks.py --cold`), plus optional **Computed Markdown** (`claims.py`) and bilingual AST parity checks |

---

## Use the CLI standalone (no agent required)

Requires Python 3.11+ with `nbformat`, `nbclient`, and `ipykernel` (with a matching `python3` Jupyter kernel). Run only trusted code.

```bash
python -m pip install nbformat nbclient ipykernel

# 1. Start from a minimal Python builder (or pass any existing .ipynb directly)
python scripts/lesson.py --init build.py
python scripts/lesson.py build.py --out lesson.ipynb --force

# 2. Audit portability + replay in a fresh kernel & empty directory
python scripts/verify_notebooks.py --cold lesson.ipynb
```

For maintained or bilingual releases where prose numbers and comparison wording ("higher / lower / equal") must stay mechanically synced with execution results, add `--require-claims` and `--strict-images` (or `--bundle release.zip` to package verified bytes with `SHA256SUMS`).

---

## Documentation map

- [SKILL.md](SKILL.md) — Core Quick workflow and optional rigor add-ons
- [references/suite.md](references/suite.md) — Multi-volume course & paper-companion workflow
- [references/verification.md](references/verification.md) — Replay, volatile output normalization, computed Markdown, and ZIP bundling
- [references/bilingual.md](references/bilingual.md) — Shared-truth `zh` + `en` pair builder and AST parity gates
- [references/cross-platform.md](references/cross-platform.md) — Colab guard rules, CJK font chain, and publication figure spec
- [references/style-guide.md](references/style-guide.md) — Tutorial vs academic register guidelines
- [references/interop.md](references/interop.md) — Complementary tools (Jupyter Book, Quarto, nbmake, tueplots)

## License

[MIT](LICENSE). Each gallery notebook includes the license notice of its upstream repository.

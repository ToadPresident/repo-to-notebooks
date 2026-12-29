# repo-to-notebooks

[![Notebook regression](https://github.com/ToadPresident/repo-to-notebooks/actions/workflows/verify.yml/badge.svg)](https://github.com/ToadPresident/repo-to-notebooks/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Turn any code or research repository into interactive, Colab-ready Jupyter lessons—grounded in real source, proven with exercise mutation tests, and verified against drift.**

Works as an agent skill for Claude Code, Codex, OpenCode, and any `SKILL.md`-compatible coding agent—or as a standalone Python CLI toolkit.

---

## See what it builds (4 real repositories, click to run in Colab)

**Spotlight — `scikit-learn` (`StandardScaler`):** *Why does `StandardScaler()` silently stop scaling millisecond Unix timestamps (`std = 3.70` → stays `3.70` instead of `1.00`) and let one column hijack **87.3%** of downstream PCA variance instead of **33.3%**?* Inside `_is_constant_feature` (`sklearn/preprocessing/_data.py:69-82`), any feature below $\sigma_{\text{crit}} = N|\mu|\varepsilon/\sqrt{1-N\varepsilon}$ is flagged as constant (`scale_ = 1.0`).

[![Discontinuous cliff in StandardScaler output std and downstream PCA PC1 variance hijack from 33.3% to 87.3%](gallery/notebooks/sklearn-cliff.png)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/sklearn_scaler.en.ipynb)

| Repository & Question | English | 中文 |
|---|---|---|
| **scikit-learn** · The `StandardScaler` precision cliff that hijacks PCA (33.3% → 87.3%) | [Notebook](gallery/notebooks/sklearn_scaler.en.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/sklearn_scaler.en.ipynb) | [讲义](gallery/notebooks/sklearn_scaler.zh.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/sklearn_scaler.zh.ipynb) |
| **micrograd** · Why accuracy rises (50% → 81%) while hinge loss nearly doubles in one step | [Notebook](gallery/notebooks/micrograd.en.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/micrograd.en.ipynb) | [讲义](gallery/notebooks/micrograd.zh.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/micrograd.zh.ipynb) |
| **ruptures** · A 5-point signal where PELT pruning misses the global optimum | [Notebook](gallery/notebooks/ruptures.en.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/ruptures.en.ipynb) | [讲义](gallery/notebooks/ruptures.zh.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/ruptures.zh.ipynb) |
| **packaging** · How `prereleases=True` flips candidate filtering in 24.2 | [Notebook](gallery/notebooks/packaging.en.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/packaging.en.ipynb) | [讲义](gallery/notebooks/packaging.zh.ipynb) · [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/gallery/notebooks/packaging.zh.ipynb) |

Every gallery notebook passes **4 mechanical checks in CI**: static portability & Colab guard (0 notes), cold clean-room replay with exact PNG comparison, computed Markdown claims, and **automated exercise mutation tests** proving the suggested reader edits pass without crashing.

<details>
<summary>Preview the other three gallery figures (<code>micrograd</code>, <code>ruptures</code>, and <code>packaging</code>)</summary>

![micrograd accuracy up while hinge loss nearly doubles](gallery/notebooks/one-step.png)

![ruptures 5-point PELT pruning counterexample](gallery/notebooks/ruptures-counterexample.png)

![packaging 24.2 prerelease filter matrix](gallery/notebooks/packaging-filter.png)

</details>

Need a full multi-volume course or paper companion? Explore the [5-notebook signal-processing suite](examples/README.md) ([open overview in Colab](https://colab.research.google.com/github/ToadPresident/repo-to-notebooks/blob/main/examples/notebooks/00_overview.ipynb)) or [rebuild all 8 gallery notebooks locally](gallery/README.md).

---

## Install in 10 seconds

Install into Claude Code, Codex, OpenCode, or Cursor via the [skills CLI](https://skills.sh/docs/cli):

```bash
npx skills add ToadPresident/repo-to-notebooks --skill repo-to-notebooks
```

Or copy this directory (containing [SKILL.md](SKILL.md)) into your agent's skills folder (`~/.claude/skills/repo-to-notebooks`, `~/.codex/skills/repo-to-notebooks`, or `~/.config/opencode/skills/repo-to-notebooks`).

### Example prompts

Open any repository you want to understand or teach, and ask your agent:

> **Quick lesson (EN):** Use `repo-to-notebooks` to explain one surprising or central behavior in this repository. Build one executed, visual, Colab-ready notebook with verified source citations and a tested exercise I can tweak.

> **单本中文讲义：** 用 `repo-to-notebooks` 把当前项目里一个核心或反直觉的机制讲清楚。给我一本已经跑过、带图、可一键在 Colab 运行的中文 Notebook，核验源码依据并留一个改参可跑通的练习。

> **Multi-volume course / paper companion:** Use `repo-to-notebooks` in **Suite** mode to turn this pipeline into a bilingual (`zh` + `en`) course: one thin `00` overview that chains the real stage outputs + one standalone notebook per module.

---

## Why install a Skill instead of just prompting an AI?

Plain prompts—especially on fast/lightweight models—consistently fail in five mechanical ways that `repo-to-notebooks` catches automatically:

| Common failure in AI-generated notebooks | Mechanical gate in `repo-to-notebooks` |
|---|---|
| **Wrong line numbers, defaults, or misattributed symbols** | `scripts/scout.py` extracts exact `file:start-end` & verbatim defaults (including `__init__` when querying a class); `verify_notebooks.py --repo / --module --require-sources` strictly validates `.py:line`, full containment of ranges, and exact `Class.method` qualnames against the real AST |
| **"Try it" exercises that crash when readers change the parameter** | **Full-notebook exercise mutation testing**: `exercise(..., try_values=[...])` mutates top-level parameters via AST and re-executes the entire notebook in a clean kernel—hardcoded assertions in the exercise *or* downstream cells fail loudly |
| **Dependency contradictions or broken local-checkout imports** | Clean-room cold replay in an empty directory (`verify_notebooks.py --cold`), unexpected `stderr` rejection, prose optionality contradiction checks, and AST third-party import verification against `metadata.r2n_deps` / `--declared-deps` |
| **Colab / Windows / CJK plotting glitches** | AST-checked Colab guard (tracks import & rebinding aliases), Windows shell glob support, UTF-8 checks, non-blocking CJK font chain + glyph gate (`assets/plot_style.py`), and automatic CJK font prerequisite disclosure checks |
| **Silent prose-vs-code drift in maintained or bilingual notebooks** | Optional **Computed Markdown** (`claims.py`) binds summaries, tables, and comparisons (`higher / lower / equal`) to executed scalars, plus bilingual AST parity |

---

## Use the CLI standalone (no agent required)

Requires Python 3.11+ with `nbformat`, `nbclient`, and `ipykernel` (with a matching `python3` Jupyter kernel). Run only trusted code.

```bash
python -m pip install nbformat nbclient ipykernel

# 1. Scout exact source ranges, library defaults, and upstream tests
python scripts/scout.py --module sklearn.preprocessing._data --symbol StandardScaler --symbol _is_constant_feature

# 2. Start from a minimal builder (or execute any existing .ipynb cleanly)
python scripts/lesson.py --init build.py
python scripts/lesson.py build.py --out lesson.ipynb --force

# 3. Audit portability + cold replay + test declared exercise mutations + verify citations
python scripts/verify_notebooks.py --cold --require-exercises --dump-images /tmp/nb_figs lesson.ipynb
```

Add `--repo <path>` (or `--module <pkg>`) to verify Markdown `.py` citations, `--require-claims` and `--strict-images` for locked prose/figure regression, or `--bundle release.zip` to archive the verified bytes with `SHA256SUMS`.

---

## Documentation map

- [SKILL.md](SKILL.md) — Core Quick workflow, scouting, exercise testing, and optional rigor add-ons
- [references/suite.md](references/suite.md) — Multi-volume course & paper-companion workflow
- [references/verification.md](references/verification.md) — Cold replay, exercise mutation testing, source grounding, computed Markdown, and ZIP bundling
- [references/bilingual.md](references/bilingual.md) — Shared-truth `zh` + `en` pair builder and AST parity gates
- [references/cross-platform.md](references/cross-platform.md) — Colab guard rules, CJK font chain, and publication figure spec
- [references/style-guide.md](references/style-guide.md) — Tutorial vs academic register guidelines
- [references/interop.md](references/interop.md) — Complementary tools (Jupyter Book, Quarto, nbmake, tueplots)

## License

[MIT](LICENSE). Each gallery notebook includes the license notice of its upstream repository.

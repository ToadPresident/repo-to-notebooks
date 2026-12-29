# repo-to-notebooks

Turn a question about a repository into a runnable Jupyter lesson. Open it with the results already visible, change the inputs and run it again. For larger projects, build a course with a short overview and one notebook per method.

**Why did micrograd get more training examples right while its loss nearly doubled?** One update on 100 synthetic points raised accuracy from 50% to 81%. Hinge loss also measures how far predictions miss the margin. A few large errors can outweigh many correct classifications.

[![Training accuracy rose from 50% to 81% and total loss from 0.896 to 1.724 after one update](gallery/notebooks/one-step.png)](gallery/notebooks/micrograd.en.ipynb)

| Try a real repository | English | 中文 |
|---|---|---|
| **micrograd** · Change the learning rate and compare the same batch | [Run the experiment](gallery/notebooks/micrograd.en.ipynb) | [准确率和损失为何同时上升](gallery/notebooks/micrograd.zh.ipynb) |
| **ruptures** · Find a five-point case where pruning misses the optimum | [Check every split](gallery/notebooks/ruptures.en.ipynb) | [五个点的变点搜索反例](gallery/notebooks/ruptures.zh.ipynb) |
| **packaging** · See which versions pass a prerelease filter | [Inspect the candidates](gallery/notebooks/packaging.en.ipynb) | [预发布版本如何改变筛选](gallery/notebooks/packaging.zh.ipynb) |

These lessons include the relevant upstream definitions, small inputs and license notices. [Rebuild the gallery](gallery/README.md) or explore the [five-notebook signal processing course](examples/README.md).

## Install and try it

This is a skill for a coding agent. From a project where you want to use it, install the published default branch with the [skills CLI](https://skills.sh/docs/cli).

```bash
npx skills add ToadPresident/repo-to-notebooks --skill repo-to-notebooks
```

For a local checkout or an extracted release, run `npx skills add ./repo-to-notebooks --skill repo-to-notebooks` from its parent. Alternatively, copy the directory containing [SKILL.md](SKILL.md) to your agent's skills folder, for example `~/.codex/skills/repo-to-notebooks`, `~/.claude/skills/repo-to-notebooks` or `~/.config/opencode/skills/repo-to-notebooks`.

Open the repository you want to teach and ask your agent:

> Use repo-to-notebooks to explain one surprising behavior in this repository to a Python beginner. Make one executed notebook with a small example, a source link and a change I can try. Save it as lesson.ipynb.

> 用 repo-to-notebooks 把当前项目里一个容易误解的行为讲清楚。给我一本已经跑过的中文 Notebook，展示输入、结果、源码依据，再留一个能改参数验证的练习。

**Quick** delivers one lesson. **Suite** adds a fact baseline, method volumes, an end-to-end overview, an independent review and a checked archive. Ask for a bilingual course when both audiences need the same experiment. [Full workflow](references/suite.md) · [Bilingual checks](references/bilingual.md) · [Colab setup](references/cross-platform.md)

## Run the starter locally

Python 3.11+ and a matching `python3` Jupyter kernel are required. Run from this checkout in a fresh environment. This example works without an agent. Replace the starter's small counting experiment with your own code.

```bash
python -m pip install nbformat nbclient ipykernel
python scripts/lesson.py --init build.py
python scripts/lesson.py build.py --out lesson.ipynb
python scripts/verify_notebooks.py --cold --require-claims lesson.ipynb
```

Only run code you trust. The builder preserves existing files. Choose a new output path after editing. The notebook is standalone once its stated dependencies are installed.

## What gets checked

- The verifier clears stored results and runs each notebook in a fresh kernel and empty working directory. It compares saved streams, tables and rich output with the new execution. Use `--strict-images` to compare image bytes in the build environment.
- The builder renders registered summaries, comparisons and tables from a named result cell. A changed number or reversed comparison in the saved Markdown fails replay. For bilingual pairs, supply both files together.
- Exact replay checks consistency. Review the method, evidence and other prose independently. Legacy notebooks without registered claims get an explicit notice. New ZIPs require bindings by default.
- Report the environments actually tested. A static portability check does not establish that a notebook ran on another OS or in Colab.

[Verification and packaging](references/verification.md) · [Starter builder](assets/lesson.py) · [Regression workflow](.github/workflows/verify.yml) · [Related tools](references/interop.md)

## License

[MIT](LICENSE). The gallery notebooks carry the respective upstream licenses.

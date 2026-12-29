---
name: repo-to-notebooks
description: "Turn a code or research repository into an executed Jupyter lesson or a reproducible notebook series. Use for teaching a method from source, preparing a paper companion or sharing bilingual Chinese and English notebooks. Supports quick single lessons, offline replay and result verification."
license: MIT
metadata:
  version: "1.4.0"
---

# Repo to notebooks

Choose the smallest deliverable that answers the request. Keep the user's language, audience, filenames and environment constraints.

- **Quick** is the default for one question, one notebook, a walkthrough or a first look. Produce one executed notebook. Keep its builder available for corrections. Skip the suite plan, separate overview, zip and publishing unless requested.
- **Suite** is for a course, several connected methods or a paper companion. Follow the [suite workflow](references/suite.md). Build each method first and integrate their results in a thin overview.
- **Existing notebooks** may only need review or repair. Preserve originals and work from their builders where available. Report the coverage of any [verification](references/verification.md). Respect a request for inspection only.

## Quick lesson

1. Pick one observable question. Locate the implementation and its tests at the actual revision. Cite file and symbol near the explanation. Separate defaults from the chosen example. Check licensing before embedding source for redistribution.
2. Show the answer up front, then alternate short explanations, small code cells and interpretation. Trace one non-obvious step from source to output. Include a boundary case and a change the reader can try with a way to check it. Add a figure only if it helps. Name tested dependencies and limits.
3. Use a small, deterministic input. Check the central result against an independently derived value, upstream test or exhaustive example. An assertion comparing a function to itself cannot catch a wrong implementation. Use the project's pinned library if available to readers. When the notebook must travel without it, embed the required definitions, inputs and notices. Never depend on a local checkout at run time.
4. Write a builder using the starter below. Put the title and result in a first `claim` cell. Add exactly one `evidence` cell after the computation. Use its named fields for results, tables and comparisons. Check the meaning of the prose against the source even when all outputs match.
5. Execute and replay before delivery. Inspect the saved outputs and reader exercise. Fix the builder and use a fresh destination for corrections. Report what ran, the primary finding and any untested environment.

## Smallest working example

Run these commands in the output directory. Replace `<skill>` with the path containing this file. Use Python 3.11+ with nbformat, nbclient and ipykernel. Run only trusted code.

```bash
python <skill>/scripts/lesson.py --init build.py
# Edit build.py for the actual lesson. It defines a list named cells.
python <skill>/scripts/lesson.py build.py --out lesson.ipynb
python <skill>/scripts/verify_notebooks.py --cold --strict-images --require-claims lesson.ipynb
```

The runner makes `from claims import claim, evidence` available to the builder. The finished notebook needs only the dependencies used by its cells.

```python
claim("# 筛选结果\n\n共留下 {n} 行，{n:vs:limit}阈值 {limit}。", lang="zh")
# ... code that calculates kept and limit ...
evidence("dict(n=len(kept), limit=limit)")
```

Use ordinary Markdown for background and formulas. Use [computed Markdown](references/verification.md#computed-markdown) where results appear. Rebuild to update those saved cells after input changes. For both languages, use the [pair checks](references/bilingual.md). For a Colab request, use [platform setup](references/cross-platform.md). Publish externally only with authorization.

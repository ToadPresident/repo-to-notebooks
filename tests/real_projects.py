"""Small, offline regression notebooks made from three pinned upstream checkouts.

Run as python -m tests.real_projects ROOT, with ROOT/{A,B,C}/source present.
All generated notebooks stay in memory. The six known answers are independent
of notebook execution. Use the full original suites separately for paper review.
"""

import ast
import subprocess
import sys
from pathlib import Path

import nbformat as nb

from scripts.notebook_checks import locale_cell
from scripts.verify_notebooks import verify

REVISIONS = {
    "A": "7bc720e951fe422b8f8814aa5aa1b64121d26b4c",
    "B": "a3f8c437edf7d54c1a8f90aaa72638363a011765",
    "C": "d8e3b31b734926ebbcaff654279f6855a73e052f",
}


def source(root, key):
    path = root / key / "source"
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISIONS[key]:
        raise ValueError(f"unexpected {key} checkout: {revision}")
    return path


def slices(root, files):
    """Keep top-level definitions verbatim, resolving local imports in listed order."""
    lines = ["from __future__ import annotations"]
    for file in files:
        raw = (root / file).read_text(encoding="utf-8")
        for node in ast.parse(raw).body:
            if isinstance(node, ast.ImportFrom) and (
                node.level or node.module.split(".")[0] in {"__future__", "ruptures", "micrograd"}
            ):
                continue
            if isinstance(node, ast.Expr):
                continue
            first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            lines.extend(raw.splitlines()[first - 1 : node.end_lineno])
    return "\n".join(lines)


def fixture(code, test, answer, lang=None):
    cells = [
        nb.v4.new_code_cell(
            'import sys\nif "google.colab" in sys.modules:\n    pass', execution_count=1
        )
    ]
    if lang:
        selector = locale_cell(lang)
        selector.source = "\n# Harmless prefix\n" + selector.source
        selector.execution_count = 2
        cells.append(selector)
    cells.append(
        nb.v4.new_code_cell(code, metadata={"r2n": {"role": "slice"}}, execution_count=len(cells) + 1)
    )
    result = nb.v4.new_output("stream", name="stdout", text=answer + "\n")
    cells.append(nb.v4.new_code_cell(test, execution_count=len(cells) + 1, outputs=[result]))
    return nb.writes(nb.v4.new_notebook(cells=cells)).encode()


def cases(root):
    a = slices(source(root, "A") / "micrograd", ["engine.py", "nn.py"])
    for lang in ("zh", "en"):
        yield (
            f"micrograd.{lang}.ipynb",
            fixture(
                a,
                """
x = Value(-1.25)
u = x*x
y = u + u*x + (x+2).relu() + (x-2).relu()
y.backward()
m = MLP(2,[2,1])
for p, w in zip(m.parameters(), [.5,-.25,.125,-.5,.75,-.125,.625,-.25,.1875]):
    p.data = w
z = [.25,-.75]
loss = (m(z)-1)**2
loss.backward()
for p in m.parameters():
    p.data -= .0625*p.grad
print("梯度" if LANG == "zh" else "gradient", x.grad, round(m(z).data, 9))
""",
                ("梯度" if lang == "zh" else "gradient") + " 3.1875 0.586007579",
                lang,
            ),
        )

    b = slices(
        source(root, "B") / "src/ruptures",
        ["exceptions.py", "utils/utils.py", "base.py", "costs/costl2.py", "detection/pelt.py"],
    )
    yield (
        "ruptures.ipynb",
        fixture(
            b,
            """
import numpy as np
x = np.array([[71,-4],[0,1],[3,-1],[1,4],[-3,5],[86,-4]],float)
print(CostL2().fit(x).error(1,5))
x = np.array([0,1,0,-1,0,1,0,5,6,5,6,5,6,5,-2,-3,-2,-2,-3],float)
print(Pelt(custom_cost=CostL2(), jump=4).fit_predict(x,pen=30))
""",
            "41.5\n[8, 12, 19]",
        ),
    )

    c = slices(
        source(root, "C") / "src/packaging",
        ["_structures.py", "version.py", "utils.py", "specifiers.py"],
    )
    yield (
        "packaging.ipynb",
        fixture(
            c,
            """
print(Version('02!001.0rc01+LOCAL-2'))
for rule in ('>=1.1', ''):
    print(list(SpecifierSet(rule).filter(['1.2a1'])))
print(list(SpecifierSet('==1.1').filter(['1.1rc1','1.1+cpu.1','1.1','1.1.post1'])))
""",
            "2!1.0rc1+local.2\n[]\n['1.2a1']\n['1.1+cpu.1', '1.1']",
        ),
    )


if __name__ == "__main__":
    verify(dict(cases(Path(sys.argv[1]))), cold=True)

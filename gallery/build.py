"""Rebuild six short lessons with pinned upstream sources, without downloading anything."""

import argparse
import base64
import json
from pathlib import Path

import nbformat as nb
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md

from scripts.claims import claim, evidence
from scripts.lesson import build
from scripts.notebook_checks import check_pair, locale_cell
from tests.real_projects import REVISIONS, slices, source

HERE = Path(__file__).resolve().parent


def micrograd(lang, say):
    data = json.loads((HERE / "moons.json").read_text(encoding="utf-8"))
    return [
        claim(
            say(
                "# 同一步更新，准确率和损失为何都上升？\n\n在 {n} 个训练点上，准确率从 {a}% 升至 {b}%，"
                "更新后的总损失 {after:.6f} {after:vs:before}更新前的 {before:.6f}。这里只测训练集。",
                "# Why did accuracy and loss both rise?\n\nOn {n} training points, accuracy rose from "
                "{a}% to {b}%. The new loss, {after:.6f}, was {after:vs:before} the initial {before:.6f}. "
                "These are training results only.",
            ),
            lang=lang,
        ),
        md(
            say(
                "## 1　从同一批样本开始\n\n用 micrograd 的 Value 和 MLP 重算一次全批量更新。"
                "下面内嵌双月数据，由 scikit-learn 的 make_moons 生成，噪声 0.1，NumPy 种子 1337。标签为 ±1。",
                "## 1　Hold the batch fixed\n\nUse micrograd’s Value and MLP for one full-batch step. "
                "The embedded two-moons data came from scikit-learn make_moons with noise 0.1, "
                "NumPy seed 1337 and labels mapped to ±1.",
            )
        ),
        code(
            f"X, y = {data['X']!r}, {data['y']!r}",
            metadata={"jupyter": {"source_hidden": True}},
        ),
        md(
            say(
                "判对只要求得分符号正确。铰链损失还看间隔，间隔小于 1 就会产生惩罚。"
                "总损失再加所有参数（含偏置）的平方惩罚。",
                "Accuracy counts correct signs. Hinge loss also charges correct predictions with a "
                "margin below one. Add a squared penalty on every parameter, including biases.",
            )
        ),
        code("""random.seed(1337)
model = MLP(2, [16, 16, 1])
params = model.parameters()
def measure():
    scores = [model(list(map(Value, row))) for row in X]
    hinge = [(1 - t * s).relu() for t, s in zip(y, scores)]
    loss = sum(hinge) * (1 / len(y)) + 1e-4 * sum(p*p for p in params)
    hits = sum((s.data > 0) == (t > 0) for t, s in zip(y, scores))
    return loss, hits, max(v.data for v in hinge)

initial, correct0, peak0 = measure()
print("before", correct0, round(initial.data, 6), round(peak0, 3))"""),
        md(
            say(
                "## 2　只走一步\n\n先求梯度，再把步长设为 1。更新参数后要重新执行前向计算。",
                "## 2　Take one step\n\nCompute gradients, use step size 1, then score again with the new parameters.",
            )
        ),
        code("""model.zero_grad()
initial.backward()
start = [(p.data, p.grad) for p in params]
def step(rate):
    for p, (w, g) in zip(params, start):
        p.data = w - rate*g
    return measure()

updated, correct1, peak1 = step(1)
assert (correct0, correct1) == (50, 81)
assert [round(v.data, 6) for v in (initial, updated)] == [0.895844, 1.723591]
print("after", correct1, round(updated.data, 6), round(peak1, 3))"""),
        evidence(
            "dict(n=len(y), a=100*correct0//len(y), b=100*correct1//len(y), "
            "before=round(initial.data, 6), after=round(updated.data, 6), peak0=round(peak0, 3), peak1=round(peak1, 3))"
        ),
        claim(
            say(
                "| 状态 | 训练准确率 | 总损失 | 最大单点铰链损失 |",
                "| State | Train accuracy | Total loss | Max hinge loss |",
            )
            + "\n|---|---:|---:|---:|\n| 0 | {a}% | {before:.6f} | {peak0:.3f} |"
            "\n| 1 | {b}% | {after:.6f} | {peak1:.3f} |",
            lang=lang,
        ),
        code("""import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8), layout="constrained")
for ax, title, vals, labels, top in [
    (axes[0], "Train accuracy", [correct0, correct1], [f"{100*v/len(y):.0f}%" for v in (correct0,correct1)], 105),
    (axes[1], "Total loss", [initial.data, updated.data], [f"{v.data:.3f}" for v in (initial, updated)], 2.2),
]:
    bars = ax.barh(["Before", "After"], vals, height=.58, color=["#64809D", "#00796B"])
    ax.invert_yaxis()
    ax.set_title(title, loc="left", weight="bold", pad=9)
    ax.bar_label(bars, labels=labels, padding=5, weight="bold")
    ax.set_xlim(0, top)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
plt.show()"""),
        md(
            say(
                "## 3　试一试\n\n判错的样本可以更少，但个别点的惩罚更重。比较表中最后一列。"
                "从同一初值把步长缩小到 0.1，总损失还会上升吗？改动下面的步长复查。",
                "## 3　Try it\n\nFewer errors can coexist with larger penalties on individual points. "
                "Compare the last column. Reset to the same weights and try a 0.1 step. Does loss still rise?",
            )
        ),
        code("""rate = 0.1
trial, hits, _ = step(rate)
print("loss", round(trial.data, 6), "hits", hits)
if rate == 0.1:
    assert round(trial.data, 6) == 0.472609"""),
    ]


def ruptures(lang, say):
    return [
        claim(
            say(
                "# 五个点，剪枝后还最优吗？\n\n这版 Pelt 的按段目标为 {fraction}，{actual:vs:best}穷举的 {best}。",
                "# Does pruning preserve the optimum here?\n\nOn five points the pinned Pelt implementation "
                "returns a per-segment objective of {fraction}, {actual:vs:best} the exhaustive minimum of {best}.",
            ),
            lang=lang,
        ),
        md(
            say(
                "## 1　固定搜索规则\n\n每段的代价为段内残差平方和加 1。最短段长为 2，逐点搜索。"
                "右端点列表含序列末尾，最后一个端点不算内部变点。",
                "## 1　Fix the rules\n\nCharge squared deviations from the segment mean plus 1 per segment. "
                "Search every position with a minimum length of two. The last endpoint is the sequence length.",
            )
        ),
        code("""from fractions import Fraction
import numpy as np
x = np.array([0, 1, 2, 2, 0], dtype=float)
def search(pen):
    return Pelt(custom_cost=CostL2(), min_size=2, jump=1).fit_predict(x, pen=pen)
chosen = search(1)
print("Pelt", chosen)
assert chosen == [2, 5]"""),
        md(
            say(
                "## 2　不用库核算\n\n五个点最多容纳两段。合法内部切点只有 2 和 3，也可以不切。"
                "用有理数计算每段平方和减去总和的平方除以段长。",
                "## 2　Check by enumeration\n\nFive points allow at most two segments. Cut at 2, at 3, "
                "or keep the whole signal. Compute each sum of squares about the mean with exact fractions.",
            )
        ),
        code("""def score(ends, pen):
    total = Fraction()
    for a, b in zip([0] + ends, ends):
        values = list(map(int, x[a:b]))
        total += sum(v*v for v in values) - Fraction(sum(values)**2, b-a) + pen
    return total

choices = [[5], [2,5], [3,5]]
for ends in choices:
    print(ends, score(ends, 1))
obj = score(chosen, 1)
opt = min(score(row, 1) for row in choices)
assert (obj, opt) == (Fraction(31, 6), 5)"""),
        evidence(
            "dict(fraction=str(obj), actual=float(obj), best=int(opt), alternative=str(score([3,5],1)))"
        ),
        claim(
            "| Endpoints | J |\n|---|---:|\n| [5] | {best} |\n| [2, 5] | {fraction} |"
            "\n| [3, 5] | {alternative} |",
            lang=lang,
        ),
        md(
            say(
                "## 3　哪一步排除了整段？\n\n在 Pelt._seg 的终点 4，起点 0 的代价超过当前最优值加一次罚项，"
                "于是被移除。新起点 4 又无法独自覆盖仅剩的一个点。下面核对这个条件。"
                "结论限于这个提交与参数。练习：把罚项调到 2，检查两个答案是否一致。",
                "## 3　Where did the whole segment go?\n\nAt endpoint 4, Pelt._seg drops start 0 because "
                "its cost exceeds the best prefix cost plus one penalty. Start 4 cannot cover the final point "
                "alone under the minimum length. Check the pruning condition below. This example concerns "
                "the pinned implementation and settings. Try penalty 2 and compare the two answers.",
            )
        ),
        code("""assert score([4], 1) > score([2,4], 1) + 1
pen = 2
print(search(pen), score(search(pen), pen), min(score(row, pen) for row in choices))"""),
    ]


def packaging(lang, say):
    return [
        claim(
            say(
                "# 哪些版本进了候选集？\n\n在 {valid} 行有效输入中，默认保留 {normal} 行，允许预发布后保留 {allow} 行。",
                "# Which versions survive?\n\nOf {valid} valid rows, the default filter keeps {normal} "
                "and allowing prereleases keeps {allow}.",
            ),
            lang=lang,
        ),
        md(
            say(
                "## 1　先排除无效字符串\n\n保留行号，避免把比较相等的不同写法合并。"
                "这里演示 packaging 24.2 的候选过滤，未做依赖求解。",
                "## 1　Parse first\n\nKeep row numbers so equivalent version spellings remain separate. "
                "This lesson covers candidate filtering in packaging 24.2. It does not solve dependencies.",
            )
        ),
        code("""rows = ["1.5", "1.4.5", "1.4.7rc1", "v1.4.4", "1.4.6+LAB_02", "1.4.5.post1",
        "1.4.6", "1.4.4.0", "1.4.7.dev1", "1.5rc1", "1.4.3", "1.4.5+cpu", "1.10", "bad", "1!1.4.6"]
valid = {}
for i, raw in enumerate(rows, 1):
    try:
        valid[i] = Version(raw)
    except InvalidVersion:
        print("invalid", i, raw)
assert len(valid) == 14"""),
        md(
            say(
                "## 2　只改变预发布策略\n\n兼容条件保留 1.4 前缀且下界为 1.4.4。排除项还会去掉 1.4.5 的本地版本。"
                "用 SpecifierSet.filter 对同一批对象运行两遍。",
                "## 2　Change one setting\n\nThe compatible-release rule requires the 1.4 prefix and a "
                "lower bound of 1.4.4. The exclusion also removes local builds of 1.4.5. "
                "Run SpecifierSet.filter twice over the same objects.",
            )
        ),
        code("""spec = SpecifierSet("~=1.4.4,!=1.4.5")
def retained(policy=None):
    kept = list(spec.filter(valid.values(), prereleases=policy))
    return [i for i, v in valid.items() if any(v is item for item in kept)]
normal, allow = retained(), retained(True)
print(normal, allow)
assert normal == [4, 5, 6, 7, 8]
assert allow == [3, 4, 5, 6, 7, 8, 9]"""),
        evidence(
            "dict(valid=len(valid), normal=len(normal), allow=len(allow), "
            "extra=', '.join(rows[i-1] for i in allow if i not in normal))"
        ),
        claim(
            say("新增的是 {extra}。", "The added candidates are {extra}."), lang=lang
        ),
        md(
            say(
                "## 3　试一试\n\n放行预发布仍要满足版本前缀。预测 1.5rc1、1.4.7rc1 和 1.4.5+cpu 的去留，再改例子验证。",
                "## 3　Try it\n\nAllowing prereleases still leaves the prefix and exclusion tests in place. "
                "Predict the outcome for 1.5rc1, 1.4.7rc1 and 1.4.5+cpu. Then try your own inputs.",
            )
        ),
        code("""for raw in ["1.5rc1", "1.4.7rc1", "1.4.5+cpu"]:
    print(raw, spec.contains(raw, prereleases=True))"""),
    ]


PROJECTS = [
    (
        "A",
        "karpathy/micrograd",
        "micrograd",
        ["engine.py", "nn.py"],
        "LICENSE",
        micrograd,
        "Matplotlib",
    ),
    (
        "B",
        "deepcharles/ruptures",
        "src/ruptures",
        [
            "exceptions.py",
            "utils/utils.py",
            "base.py",
            "costs/costl2.py",
            "detection/pelt.py",
        ],
        "LICENSE",
        ruptures,
        "NumPy",
    ),
    (
        "C",
        "pypa/packaging",
        "src/packaging",
        ["_structures.py", "version.py", "utils.py", "specifiers.py"],
        "LICENSE.BSD",
        packaging,
        "",
    ),
]


def generate(root, out):
    out.mkdir(parents=True, exist_ok=False)
    for key, repo, folder, files, license_file, author, deps in PROJECTS:
        checkout = source(root, key)
        text = slices(checkout / folder, files)
        license_text = (checkout / license_file).read_text(encoding="utf-8")
        link = f"https://github.com/{repo}/tree/{REVISIONS[key]}/{folder}"
        pair = []
        for lang in ("zh", "en"):

            def say(zh, en, lang=lang):
                return zh if lang == "zh" else en

            cells = author(lang, say)
            info = (
                say("内嵌源码", "Embedded definitions")
                + f" · [{repo} @ {REVISIONS[key][:9]}]({link})"
            )
            info += " · Python 3.11+, IPython" + (", " + deps if deps else "")
            info += "\n\n" + ", ".join(files)
            info += "\n\n" + say(
                "按原样提取顶层定义，合并到同一命名空间。只演示本页调用的接口。可折叠下方源码。",
                "Top-level definitions share a namespace here. Only the APIs used below are covered. Collapse the next cell to focus on the experiment.",
            )
            cells[1:1] = [
                md(info),
                locale_cell(lang),
                code(
                    text,
                    metadata={
                        "jupyter": {"source_hidden": True},
                        "r2n": {"role": "slice"},
                    },
                ),
            ]
            cells.append(
                md(
                    "### "
                    + say("上游许可", "Upstream license")
                    + "\n\n```text\n"
                    + license_text
                    + "\n```"
                )
            )
            doc = build(cells)
            pair.append(doc)
            file = out / f"{author.__name__}.{lang}.ipynb"
            nb.write(doc, file)
            print(file, flush=True)
        check_pair(*pair)
        if key == "A":
            (png,) = [
                o.data["image/png"]
                for cell in pair[1].cells
                for o in cell.get("outputs", [])
                if "image/png" in o.get("data", {})
            ]
            (out / "one-step.png").write_bytes(base64.b64decode(png))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, help="parent of A/source, B/source and C/source"
    )
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    generate(args.root, args.out)

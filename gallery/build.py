"""Rebuild six bilingual, Colab-ready lessons with pinned upstream sources."""

import argparse
import base64
import json
from pathlib import Path

import nbformat as nb
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md

from scripts.claims import claim, evidence, exercise
from scripts.lesson import build
from scripts.notebook_checks import check_pair, locale_cell
from tests.real_projects import REVISIONS, slices, source

HERE = Path(__file__).resolve().parent
COLAB_BASE = (
    "https://colab.research.google.com/github/ToadPresident/repo-to-notebooks"
    "/blob/main/gallery/notebooks/"
)

PLOT_HELPER = """import io, pathlib, platform, warnings
import matplotlib.pyplot as plt
from matplotlib import font_manager
from IPython.display import Image, display

def _setup_style(lang):
    cjk_names = [
        "PingFang SC", "Heiti SC", "Hiragino Sans GB", "STHeiti",
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC",
        "Source Han Sans SC", "WenQuanYi Micro Hei",
    ]
    chosen = "DejaVu Sans"
    if lang == "zh":
        avail = {f.name for f in font_manager.fontManager.ttflist}
        found = next((n for n in cjk_names if n in avail), None)
        if not found:
            candidates = {
                "Darwin": ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Light.ttc"],
                "Windows": ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"],
                "Linux": [
                    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
                    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                ],
            }.get(platform.system(), [])
            for p in candidates:
                if pathlib.Path(p).exists():
                    font_manager.fontManager.addfont(p)
                    found = font_manager.FontProperties(fname=p).get_name()
                    break
        if not found and "Arial Unicode MS" in avail:
            found = "Arial Unicode MS"
        chosen = found or chosen
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen, *cjk_names, "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    })

def _show_checked(fig, dpi=180):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    bad = [str(w.message) for w in caught if "Glyph" in str(w.message) or "findfont" in str(w.message)]
    assert not bad, f"Font/glyph warning: {bad}"
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(data=buf.getvalue()))"""


def _colab_badge(filename: str) -> str:
    return (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"({COLAB_BASE}{filename})"
    )


def _colab_setup(pip_pkgs: list[str], *, cjk: bool = True) -> str:
    lines = [
        "# Optional Colab setup (skipped automatically in local offline runs)",
        "import sys",
        'if "google.colab" in sys.modules:',
        "    import subprocess",
    ]
    if pip_pkgs:
        pkgs = ", ".join(repr(p) for p in pip_pkgs)
        lines.append(
            f'    subprocess.run([sys.executable, "-m", "pip", "install", "-q", {pkgs}], check=False)'
        )
    if cjk:
        lines.extend(
            [
                '    subprocess.run(["apt-get", "-y", "-q", "install", "fonts-noto-cjk"], check=False)',
                "    import pathlib",
                "    from matplotlib import font_manager",
                '    for _p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",',
                '               "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"]:',
                "        if pathlib.Path(_p).exists():",
                "            font_manager.fontManager.addfont(_p)",
                "            break",
            ]
        )
    return "\n".join(lines)


def micrograd(lang, say):
    data = json.loads((HERE / "moons.json").read_text(encoding="utf-8"))
    badge = _colab_badge(f"micrograd.{lang}.ipynb")
    return [
        claim(
            say(
                f"# 同一步更新，准确率和损失为何同时上升？\n\n{badge}\n\n"
                "在 {n} 个训练点上，仅走一步（步长 `1.0`）就让训练准确率从 **{a}% 升至 {b}%**，"
                "但总损失 **{after:.6f}** 却{after:vs:before}更新前的 **{before:.6f}**（接近翻倍）。"
                "原因在于：准确率只看符号，铰链损失还惩罚间隔误差——少数极端错分点的惩罚（最大单点损失飙至 **{peak1:.3f}**）压过了多数正确点。结果仅针对该训练集。",
                f"# Why did accuracy and loss both rise in one step?\n\n{badge}\n\n"
                "On {n} training points, a single update (step size `1.0`) raised training accuracy from "
                "**{a}% to {b}%**, yet total loss (**{after:.6f}**) was {after:vs:before} the initial "
                "**{before:.6f}** (nearly double). Accuracy only checks the sign, while hinge loss penalizes "
                "margin violations—a handful of severe errors (max per-point loss **{peak1:.3f}**) outweighed "
                "the newly correct points. Results are on this training batch only.",
            ),
            lang=lang,
        ),
        md(
            say(
                "## 1　固定同一批双月数据\n\n"
                "使用 `karpathy/micrograd` 的 `Value` (`micrograd/engine.py:2-94`)、`Value.backward` (`micrograd/engine.py:54-70`) "
                "和 `MLP` (`micrograd/nn.py:45-60`) 执行一次全批量更新。"
                "数据由 scikit-learn `make_moons(n_samples=100, noise=0.1)`、NumPy 种子 `1337` 生成，标签映射为 ±1。",
                "## 1　Hold one two-moons batch fixed\n\n"
                "We run one full-batch step with `Value` (`micrograd/engine.py:2-94`), `Value.backward` (`micrograd/engine.py:54-70`), "
                "and `MLP` (`micrograd/nn.py:45-60`) from `karpathy/micrograd`. "
                "The 100 points come from scikit-learn `make_moons(n_samples=100, noise=0.1)` with NumPy seed `1337` and labels in ±1.",
            )
        ),
        code(
            f"X, y = {data['X']!r}, {data['y']!r}",
            metadata={"jupyter": {"source_hidden": True}},
        ),
        md(
            say(
                "判对只要求预测得分符号与标签一致；铰链损失 `max(0, 1 - y·s)` 还会惩罚间隔不足 1 的样本，"
                "总损失再加所有参数（含偏置）的 `1e-4` 平方正则。",
                "Accuracy only requires `score` and `y` to share a sign. Hinge loss `max(0, 1 - y·s)` also "
                "penalizes margins below 1, plus `1e-4` squared L2 regularization on every parameter (including biases).",
            )
        ),
        code("""random.seed(1337)
model = MLP(2, [16, 16, 1])
params = model.parameters()

def measure():
    scores = [model(list(map(Value, row))) for row in X]
    hinge = [(1 - t * s).relu() for t, s in zip(y, scores)]
    loss = sum(hinge) * (1 / len(y)) + 1e-4 * sum(p * p for p in params)
    hits = sum((s.data > 0) == (t > 0) for t, s in zip(y, scores))
    per_point = sorted((v.data for v in hinge), reverse=True)
    return loss, hits, per_point

initial, correct0, hinge0 = measure()
print(f"before: hits={correct0}/{len(y)}, loss={initial.data:.6f}, max_hinge={hinge0[0]:.3f}")"""),
        md(
            say(
                "## 2　执行一步梯度更新并拆解损失尾端\n\n"
                "注意 `MLP` 反向传播前必须 `zero_grad()`；这里以演示步长 `1.0`（非库默认值，micrograd 本身无内置优化器）更新后重新前向评估。",
                "## 2　Take one gradient step and inspect the loss tail\n\n"
                "Call `zero_grad()` before `backward()`. Micrograd does not ship a default optimizer; "
                "we use an explicit step size of `1.0` and re-evaluate the same batch.",
            )
        ),
        code("""model.zero_grad()
initial.backward()
start = [(p.data, p.grad) for p in params]

def step(rate):
    for p, (w, g) in zip(params, start):
        p.data = w - rate * g
    return measure()

updated, correct1, hinge1 = step(1.0)
assert (correct0, correct1) == (50, 81)
assert [round(v.data, 6) for v in (initial, updated)] == [0.895844, 1.723591]
print(f"after:  hits={correct1}/{len(y)}, loss={updated.data:.6f}, max_hinge={hinge1[0]:.3f}")"""),
        evidence(
            "dict(n=len(y), a=100*correct0//len(y), b=100*correct1//len(y), "
            "before=round(initial.data, 6), after=round(updated.data, 6), "
            "peak0=round(hinge0[0], 3), peak1=round(hinge1[0], 3))"
        ),
        claim(
            say(
                "| 状态 | 训练准确率 | 总损失 | 最大单点铰链损失 |",
                "| State | Train accuracy | Total loss | Max single-point hinge loss |",
            )
            + "\n|---|---:|---:|---:|\n| 0 | {a}% | {before:.6f} | {peak0:.3f} |"
            "\n| 1 | {b}% | {after:.6f} | {peak1:.3f} |",
            lang=lang,
        ),
        code(
            PLOT_HELPER
            + """

_setup_style(LANG)
T = {
    "zh": {
        "acc": "训练准确率（上升）",
        "loss": "总损失（接近翻倍）",
        "tail": "前 10 个最难样本的单点铰链损失",
        "states": ["更新前", "步长 1.0 后"],
        "rank": "按损失排序的样本名次",
        "hinge": "单点铰链损失",
        "before": "更新前",
        "after": "步长 1.0 后",
    },
    "en": {
        "acc": "Train accuracy (up)",
        "loss": "Total loss (nearly 2x)",
        "tail": "Top-10 hardest points by hinge loss",
        "states": ["Before", "Step 1.0"],
        "rank": "Sample rank (worst first)",
        "hinge": "Per-point hinge loss",
        "before": "Before",
        "after": "After step 1.0",
    },
}[LANG]

fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.1), layout="constrained")
for ax, title, vals, labels, top, colors in [
    (axes[0], T["acc"], [correct0, correct1], [f"{100*v/len(y):.0f}%" for v in (correct0, correct1)], 108, ["#64809D", "#009E73"]),
    (axes[1], T["loss"], [initial.data, updated.data], [f"{v.data:.3f}" for v in (initial, updated)], 2.25, ["#64809D", "#D55E00"]),
]:
    bars = ax.barh(T["states"], vals, height=0.52, color=colors)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", weight="bold", pad=8)
    ax.bar_label(bars, labels=labels, padding=6, weight="bold")
    ax.set_xlim(0, top)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])

ranks = list(range(1, 11))
axes[2].plot(ranks, hinge0[:10], "o--", color="#64809D", lw=1.8, ms=5, label=T["before"])
axes[2].plot(ranks, hinge1[:10], "s-", color="#D55E00", lw=2.0, ms=5, label=T["after"])
axes[2].set_title(T["tail"], loc="left", weight="bold", pad=8)
axes[2].set_xlabel(T["rank"])
axes[2].set_ylabel(T["hinge"])
axes[2].set_xticks(ranks)
axes[2].grid(axis="y", color="#E2E2E2", lw=0.7)
axes[2].legend(frameon=False, loc="upper right")
assert axes[0].get_title(loc="left") == T["acc"]
_show_checked(fig)"""
        ),
        md(
            say(
                "## 3　试一试：缩小步长\n\n"
                "把下面的 `rate` 从 `0.1` 改成 `0.05` 或 `0.5` 再运行。自检对任意正步长都会验证输出范围，并在默认 `rate = 0.1` 时核对精确损失值。",
                "## 3　Try it: shrink the step size\n\n"
                "Change `rate` below (for example to `0.05` or `0.5`) and re-run. The self-check validates "
                "basic invariants for any positive step size and verifies the exact loss at `rate = 0.1`.",
            )
        ),
        exercise(
            """rate = 0.1
trial, hits, tail = step(rate)
assert 0 <= hits <= len(y) and trial.data > 0 and tail[0] >= 0
if rate == 0.1:
    assert round(trial.data, 6) == 0.472609 and trial.data < initial.data
print(f"rate={rate}: hits={hits}/{len(y)}, loss={trial.data:.6f}, max_hinge={tail[0]:.3f}")""",
            try_values=[{"rate": 0.05}, {"rate": 0.5}],
        ),
    ]


def ruptures(lang, say):
    badge = _colab_badge(f"ruptures.{lang}.ipynb")
    return [
        claim(
            say(
                f"# 五个点的信号，PELT 剪枝后还是最优解吗？\n\n{badge}\n\n"
                "在这段 5 点示例上，固定版本的 `Pelt` 返回了总代价 **{fraction}**（`[2, 5]`），"
                "{actual:vs:best}穷举全局最优值 **{best}**（整段 `[5]`）。"
                "原因在于剪枝步丢弃了起点 `0`，而保留的候选起点受最短段长 `min_size=2` 限制无法单独覆盖最后一个点。结论仅限于该提交版本与参数。",
                f"# Does PELT pruning preserve the global optimum on five points?\n\n{badge}\n\n"
                "On this 5-point signal, the pinned `Pelt` implementation returns per-segment objective "
                "**{fraction}** (`[2, 5]`), which is {actual:vs:best} the exhaustive optimum **{best}** "
                "(the unsplit signal `[5]`). At endpoint 4, pruning discards start `0`, leaving no candidate "
                "that can cover the final point alone under `min_size=2`. This finding is specific to the pinned revision and settings.",
            ),
            lang=lang,
        ),
        md(
            say(
                "## 1　固定搜索规则（区分库默认与本例设置）\n\n"
                "`Pelt.__init__` (`src/ruptures/detection/pelt.py:18-37`) 的库默认参数为 `min_size=2, jump=5`；本例显式设 `jump=1` 逐点搜索，罚项 `pen=1`。"
                "段代价采用 `CostL2` (`src/ruptures/costs/costl2.py:8-50`)（段内残差平方和）加每次分段罚项 `pen`。输出列表中最后一个数 `5` 是序列长度，不算内部变点。",
                "## 1　Fix the search rules (library defaults vs example settings)\n\n"
                "`Pelt.__init__` (`src/ruptures/detection/pelt.py:18-37`) defaults to `min_size=2, jump=5`; here we explicitly set `jump=1` to evaluate "
                "every grid point with penalty `pen=1` and `CostL2` (`src/ruptures/costs/costl2.py:8-50`, within-segment sum of squared deviations). "
                "The final entry `5` is the sequence length, not an interior changepoint.",
            )
        ),
        code("""from fractions import Fraction
import numpy as np

x = np.array([0, 1, 2, 2, 0], dtype=float)

def search(pen):
    return Pelt(custom_cost=CostL2(), min_size=2, jump=1).fit_predict(x, pen=pen)

chosen = search(1)
print("Pelt(pen=1) ->", chosen)
assert chosen == [2, 5]"""),
        md(
            say(
                "## 2　独立穷举全部合法切分\n\n"
                "长度 5、最短段长 2 时，合法切分只有三种：不切 `[5]`、在 2 处切 `[2, 5]`、在 3 处切 `[3, 5]`。"
                "我们不用库代码，直接用精确有理数 `Fraction` 核算每段代价。",
                "## 2　Verify by exact enumeration\n\n"
                "With length 5 and `min_size=2`, only three partitions are valid: `[5]`, `[2, 5]`, and `[3, 5]`. "
                "We compute each exact objective independently with `fractions.Fraction`.",
            )
        ),
        code("""def score(ends, pen):
    total = Fraction()
    for a, b in zip([0] + ends, ends):
        values = list(map(int, x[a:b]))
        total += sum(v * v for v in values) - Fraction(sum(values) ** 2, b - a) + pen
    return total

choices = [[5], [2, 5], [3, 5]]
scores = {tuple(ends): score(ends, 1) for ends in choices}
for ends, val in scores.items():
    print(f"{list(ends)!s:8s} -> {val} ({float(val):.4f})")
obj = scores[tuple(chosen)]
opt = min(scores.values())
assert (obj, opt) == (Fraction(31, 6), 5)"""),
        evidence(
            "dict(fraction=str(obj), actual=float(obj), best=int(opt), alternative=str(scores[(3, 5)]))"
        ),
        claim(
            say(
                "| 切分右端点 | 目标值 J（含罚项） |",
                "| Partition endpoints | Objective J (with penalty) |",
            )
            + "\n|---|---:|\n| `[5]` | {best} |\n| `[2, 5]` | {fraction} |"
            "\n| `[3, 5]` | {alternative} |",
            lang=lang,
        ),
        code(
            PLOT_HELPER
            + """

_setup_style(LANG)
T = {
    "zh": {
        "left": "5 点信号：全局最优整段 vs PELT 切分",
        "right": "全部 3 种合法切分的精确目标值（pen=1）",
        "idx": "样本下标",
        "val": "信号值",
        "signal": "原始信号",
        "opt": "最优整段 [5] 均值 = 1.0",
        "pelt": "PELT [2, 5] 分段均值",
        "obj": "目标值 J（越低越好）",
        "bars": ["[5] 最优", "[2, 5] PELT", "[3, 5]"],
    },
    "en": {
        "left": "5-point signal: global optimum vs PELT split",
        "right": "Exact objective across all 3 valid partitions (pen=1)",
        "idx": "Sample index",
        "val": "Signal value",
        "signal": "Signal x",
        "opt": "Optimal [5] mean = 1.0",
        "pelt": "PELT [2, 5] segment means",
        "obj": "Objective J (lower is better)",
        "bars": ["[5] optimal", "[2, 5] PELT", "[3, 5]"],
    },
}[LANG]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.3), layout="constrained")
idx = np.arange(len(x))
ax1.plot(idx, x, "o-", color="#333333", lw=1.6, ms=7, label=T["signal"], zorder=4)
ax1.hlines(x.mean(), -0.15, 4.15, colors="#009E73", linestyles="--", lw=2.2, label=T["opt"])
ax1.hlines(x[:2].mean(), -0.15, 1.5, colors="#D55E00", lw=2.5, label=T["pelt"])
ax1.hlines(x[2:].mean(), 1.5, 4.15, colors="#D55E00", lw=2.5)
ax1.axvline(1.5, color="#D55E00", ls=":", lw=1.4, alpha=0.8)
ax1.set_title(T["left"], loc="left", weight="bold", pad=8)
ax1.set_xlabel(T["idx"])
ax1.set_ylabel(T["val"])
ax1.set_xticks(idx)
ax1.set_ylim(-0.35, 3.05)
ax1.grid(axis="y", color="#E2E2E2", lw=0.7)
ax1.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, loc="upper left", fontsize=8.5)

vals = [float(scores[(5,)]), float(scores[(2, 5)]), float(scores[(3, 5)])]
bars = ax2.barh(T["bars"], vals, height=0.52, color=["#009E73", "#D55E00", "#64809D"])
ax2.invert_yaxis()
ax2.set_title(T["right"], loc="left", weight="bold", pad=8)
ax2.set_xlabel(T["obj"])
ax2.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=5, weight="bold")
ax2.set_xlim(0, 7.1)
assert ax1.get_title(loc="left") == T["left"]
_show_checked(fig)"""
        ),
        md(
            say(
                "## 3　剪枝在哪一步排除了整段？（附练习）\n\n"
                "在 `Pelt._seg` (`src/ruptures/detection/pelt.py:39-86`) 推进到终点 `4` 时，前缀 `[0, 4)` 的代价 `3.75` 大于 `[0, 2) + [2, 4) + pen = 3.50`，"
                "起点 `0` 因此被剪掉；随后到达终点 `5` 时，`min_size=2` 不允许长度为 1 的尾段，整段 `[0, 5)` 就再也无法构造。\n\n"
                "**试一试**：把下面的 `pen` 改成 `2` 或 `0.5`，观察 PELT 是否与穷举最优重新一致。",
                "## 3　Where did pruning drop the whole segment? (Try it)\n\n"
                "In `Pelt._seg` (`src/ruptures/detection/pelt.py:39-86`), when the loop reaches endpoint `4`, prefix `[0, 4)` costs `3.75`, "
                "which exceeds `score([2, 4], 1) + 1 = 3.50`, so start `0` is pruned. At endpoint `5`, `min_size=2` "
                "forbids a 1-point tail, making `[0, 5)` unreachable.\n\n"
                "**Try it**: change `pen` below to `2` or `0.5` and check when PELT matches the exhaustive optimum again.",
            )
        ),
        exercise(
            """assert score([4], 1) > score([2, 4], 1) + 1  # exact pruning trigger at t = 4

pen = 2
pelt_ends = search(pen)
pelt_obj = score(pelt_ends, pen)
best_ends = min(choices, key=lambda c: score(c, pen))
best_obj = score(best_ends, pen)
assert pelt_ends in choices and pelt_obj >= best_obj
if pen == 2:
    assert pelt_ends == [5] and pelt_obj == best_obj
print(f"pen={pen}: Pelt={pelt_ends} (J={pelt_obj}), optimal={best_ends} (J={best_obj}), exact_match={pelt_obj == best_obj}")""",
            try_values=[{"pen": 0.5}, {"pen": 3}],
        ),
    ]


def packaging(lang, say):
    badge = _colab_badge(f"packaging.{lang}.ipynb")
    return [
        claim(
            say(
                f"# 放行预发布版本，如何改变 `packaging` 的候选筛选？\n\n{badge}\n\n"
                "在 {valid} 行合法版本字符串上，约束 `~=1.4.4,!=1.4.5` 默认保留 **{normal} 行**，"
                "开启 `prereleases=True` 后保留 **{allow} 行**（新增 **{extra}**）。"
                "即使放行预发布版本，前缀兼容与排除规则（包括排除 `1.4.5` 的本地标签变体）依然生效。",
                f"# How does `prereleases=True` change version filtering in `packaging`?\n\n{badge}\n\n"
                "Across {valid} valid version strings, `SpecifierSet('~=1.4.4,!=1.4.5')` keeps **{normal}** rows "
                "by default and **{allow}** with `prereleases=True` (adding **{extra}**). "
                "Enabling prereleases does not relax the compatible-release prefix or the local-version exclusion.",
            ),
            lang=lang,
        ),
        md(
            say(
                "## 1　解析输入并核对库版本\n\n"
                "按行号保存解析后的 `Version` 对象，避免等价写法（如 `v1.4.4` 与 `1.4.4.0`）被集合去重。"
                "关键源码位置（`pypa/packaging` `24.2`）：`Version` 见 `version.py:161`，`SpecifierSet.filter` 见 `specifiers.py:943`，"
                "`_compare_compatible` 与 `_compare_not_equal` 见 `specifiers.py:368, 428`。本课只演示候选筛选，不含依赖求解。",
                "## 1　Parse candidate strings and record the library version\n\n"
                "We key parsed `Version` objects by 1-based row number so equal versions with distinct spellings "
                "(`v1.4.4` vs `1.4.4.0`) are both preserved. Key source symbols in `pypa/packaging` `24.2`: "
                "`Version` (`version.py:161`), `SpecifierSet.filter` (`specifiers.py:943`), `_compare_compatible` "
                "(`specifiers.py:368`), and `_compare_not_equal` (`specifiers.py:428`). Dependency resolution is out of scope.",
            )
        ),
        code("""import packaging
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

print("packaging version:", packaging.__version__)
rows = [
    "1.5", "1.4.5", "1.4.7rc1", "v1.4.4", "1.4.6+LAB_02",
    "1.4.5.post1", "1.4.6", "1.4.4.0", "1.4.7.dev1", "1.5rc1",
    "1.4.3", "1.4.5+cpu", "1.10", "bad", "1!1.4.6",
]
valid = {}
invalid_rows = []
for i, raw in enumerate(rows, 1):
    try:
        valid[i] = Version(raw)
    except InvalidVersion:
        invalid_rows.append((i, raw))
print("valid count:", len(valid), "| invalid:", invalid_rows)
assert len(valid) == 14 and invalid_rows == [(14, "bad")]"""),
        md(
            say(
                "## 2　对比默认策略与 `prereleases=True`\n\n"
                "`SpecifierSet.filter` 的库默认参数为 `prereleases=None`（仅在约束本身含预发布或找不到正式版时才放行）。"
                "注意 `!=1.4.5` 会同时排除 `1.4.5+cpu`（本地版本），但不排除 `1.4.5.post1`（后发布版本）；`1!1.4.6` 因 epoch=1 被排除。",
                "## 2　Compare the default policy against `prereleases=True`\n\n"
                "`SpecifierSet.filter` defaults to `prereleases=None` (prereleases stay hidden when final releases "
                "match and the specifier mentions no prerelease). Notice that `!=1.4.5` also drops local build `1.4.5+cpu`, "
                "keeps `1.4.5.post1`, and `1!1.4.6` fails because its epoch is `1`.",
            )
        ),
        code("""spec = SpecifierSet("~=1.4.4,!=1.4.5")

def retained(policy=None):
    kept = list(spec.filter(valid.values(), prereleases=policy))
    return [i for i, v in valid.items() if any(v is item for item in kept)]

normal, allow = retained(None), retained(True)
added = [i for i in allow if i not in normal]
assert normal == [4, 5, 6, 7, 8]
assert allow == [3, 4, 5, 6, 7, 8, 9]
# Independent cross-check against SpecifierSet.contains() on every valid row
assert [i for i, v in valid.items() if spec.contains(v, prereleases=False)] == normal
assert [i for i, v in valid.items() if spec.contains(v, prereleases=True)] == allow
print("default kept:", [rows[i - 1] for i in normal])
print("added by prereleases=True:", [rows[i - 1] for i in added])"""),
        evidence(
            "dict(valid=len(valid), normal=len(normal), allow=len(allow), "
            "extra=', '.join(rows[i - 1] for i in added))"
        ),
        claim(
            say(
                "| 筛选策略 | 保留行数 | 新增候选 |\n|---|---:|---|\n"
                "| 默认 (`prereleases=None`) | {normal} | — |\n"
                "| 放行 (`prereleases=True`) | {allow} | {extra} |",
                "| Filter policy | Kept rows | Added candidates |\n|---|---:|---|\n"
                "| Default (`prereleases=None`) | {normal} | — |\n"
                "| Allow (`prereleases=True`) | {allow} | {extra} |",
            ),
            lang=lang,
        ),
        code(
            PLOT_HELPER
            + """

_setup_style(LANG)
T = {
    "zh": {
        "title": "15 个输入在 ~=1.4.4,!=1.4.5 下的筛选结果",
        "cols": ["默认策略", "prereleases=True"],
        "legend": ["默认保留 (5)", "放行预发布新增 (2)", "被规则排除 (7)", "非法字符串 (1)"],
        "mark": {"kept": "保留", "added": "新增", "drop": "排除", "bad": "非法"},
    },
    "en": {
        "title": "Outcome of all 15 inputs under ~=1.4.4,!=1.4.5",
        "cols": ["Default", "prereleases=True"],
        "legend": ["Kept by default (5)", "Added by prereleases=True (2)", "Excluded (7)", "Invalid (1)"],
        "mark": {"kept": "kept", "added": "added", "drop": "out", "bad": "invalid"},
    },
}[LANG]

COLORS = {"kept": "#009E73", "added": "#E69F00", "drop": "#D9DFE5", "bad": "#D55E00"}
TEXT_C = {"kept": "white", "added": "#111111", "drop": "#555555", "bad": "white"}

fig, ax = plt.subplots(figsize=(7.6, 5.2), layout="constrained")
for r_idx, raw in enumerate(rows, 1):
    y_pos = len(rows) - r_idx
    for c_idx, allowed_set in enumerate([set(normal), set(allow)]):
        if r_idx not in valid:
            st = "bad"
        elif r_idx in normal:
            st = "kept"
        elif r_idx in allowed_set:
            st = "added"
        else:
            st = "drop"
        ax.barh(y_pos, 0.86, left=c_idx + 0.07, height=0.72, color=COLORS[st], edgecolor="white", lw=1)
        ax.text(c_idx + 0.5, y_pos, T["mark"][st], ha="center", va="center", color=TEXT_C[st], fontsize=8.5, weight="bold")

ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{i:2d}. {rows[i-1]}" for i in range(len(rows), 0, -1)], family="monospace", fontsize=9)
ax.set_xticks([0.5, 1.5])
ax.set_xticklabels(T["cols"], weight="bold")
ax.set_xlim(0, 2)
ax.set_ylim(-0.6, len(rows) - 0.3)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.tick_params(length=0)
ax.set_title(T["title"], loc="left", weight="bold", pad=12)
from matplotlib.patches import Patch
handles = [Patch(facecolor=COLORS[k], label=lbl) for k, lbl in zip(["kept", "added", "drop", "bad"], T["legend"])]
ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8.5)
assert ax.get_title(loc="left") == T["title"]
_show_checked(fig)"""
        ),
        md(
            say(
                "## 3　试一试：验证边界版本与自定义约束\n\n"
                "把下面的 `spec_text` 改成 `~=1.4.4,!=1.4.5.post1` 或 `>=1.4.4,<1.6` 再运行；自检会核对 `filter` 与逐项 `contains` 的一致性。",
                "## 3　Try it: test edge versions and custom specifiers\n\n"
                "Edit `spec_text` below (for example to `~=1.4.4,!=1.4.5.post1` or `>=1.4.4,<1.6`) and re-run. "
                "The self-check verifies `filter()` matches element-wise `contains()` for any valid specifier.",
            )
        ),
        exercise(
            """spec_text = "~=1.4.4,!=1.4.5"
custom_spec = SpecifierSet(spec_text)
probe = ["1.5rc1", "1.4.7rc1", "1.4.5+cpu", "1.4.5.post1"]
for raw in probe:
    print(f"{raw:12s} -> contains(prereleases=True) = {custom_spec.contains(raw, prereleases=True)}")
filtered = [i for i, v in valid.items() if any(v is item for item in custom_spec.filter(valid.values(), prereleases=True))]
by_contains = [i for i, v in valid.items() if custom_spec.contains(v, prereleases=True)]
assert filtered == by_contains
print("matched rows:", [rows[i - 1] for i in filtered])""",
            try_values=[
                {"spec_text": "~=1.4.4,!=1.4.5.post1"},
                {"spec_text": ">=1.4.4,<1.6"},
            ],
        ),
    ]


SKLEARN_LICENSE = """BSD 3-Clause License — Copyright (c) 2007-2024 The scikit-learn developers.
Full license: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/COPYING"""


def sklearn_scaler(lang, say):
    badge = _colab_badge(f"sklearn_scaler.{lang}.ipynb")
    return [
        claim(
            say(
                f"# 为什么 `StandardScaler` 会悄悄放弃缩放毫秒级时间戳？\n\n{badge}\n\n"
                "在 {n} 行、均值为 `1.7e12` 的毫秒级 Unix 时间戳列上，哪怕真实标准差为 **{std_below:.2f}**，"
                "`StandardScaler()` 也会把它判定为“近似常数列”并设 `scale_ = 1.0`——缩放后标准差仍停留在 **{z_below:.2f}**"
                "（{z_below:vs:z_above}正常缩放后的 **{z_above:.2f}**）。下游 PCA 的第一主成分占比因此从 **{pc1_clean:.1%}** 暴涨至 **{pc1_raw:.1%}**，"
                "几乎完全被这一列未缩放的时间戳劫持。",
                f"# Why does `StandardScaler` silently stop scaling millisecond timestamps?\n\n{badge}\n\n"
                "On {n} rows of millisecond Unix timestamps centered at `1.7e12`, a column with real standard "
                "deviation **{std_below:.2f}** is flagged as near-constant by `StandardScaler()` (`scale_ = 1.0`): "
                "its transformed standard deviation stays **{z_below:.2f}** ({z_below:vs:z_above} the properly scaled "
                "**{z_above:.2f}**). Downstream PCA's first component share jumps from **{pc1_clean:.1%}** to "
                "**{pc1_raw:.1%}**, hijacked by that single unscaled column.",
            ),
            lang=lang,
        ),
        md(
            say(
                "## 1　从源码推导悬崖阈值\n\n"
                "`StandardScaler` 的库默认参数为 `copy=True, with_mean=True, with_std=True`（见 `StandardScaler.__init__` (`sklearn/preprocessing/_data.py:851`)）。"
                "在 `_is_constant_feature` (`sklearn/preprocessing/_data.py:69-82`) 中，scikit-learn 用两遍方差算法的 float64 误差上界判断是否近似常数列："
                "`var <= n * eps * var + (n * mean * eps) ** 2`。一旦命中，`_handle_zeros_in_scale` (`sklearn/preprocessing/_data.py:85-117`) 就把 `scale_` 置为 `1.0`（而非 `0`），"
                "于是 `StandardScaler.transform` (`sklearn/preprocessing/_data.py:1044-1086`) 只减均值、不做除法。\n\n"
                "反解该不等式可得精确临界标准差：$\\sigma_{\\text{crit}} = N|\\mu|\\varepsilon / \\sqrt{1 - N\\varepsilon}$。",
                "## 1　Derive the exact precision cliff from source\n\n"
                "`StandardScaler` defaults to `copy=True, with_mean=True, with_std=True` (`StandardScaler.__init__` (`sklearn/preprocessing/_data.py:851`)). "
                "Inside `_is_constant_feature` (`sklearn/preprocessing/_data.py:69-82`), scikit-learn flags a feature as constant whenever "
                "`var <= n * eps * var + (n * mean * eps) ** 2`. When triggered, `_handle_zeros_in_scale` (`sklearn/preprocessing/_data.py:85-117`) "
                "replaces `scale_` with `1.0`, so `StandardScaler.transform` (`sklearn/preprocessing/_data.py:1044-1086`) subtracts the mean without dividing.\n\n"
                "Solving that inequality gives the exact critical standard deviation: $\\sigma_{\\text{crit}} = N|\\mu|\\varepsilon / \\sqrt{1 - N\\varepsilon}$.",
            )
        ),
        code("""import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print("scikit-learn version:", sklearn.__version__)
N = 10_000
MU = 1.7e12  # Unix timestamp in milliseconds (~2023-11)
EPS = np.finfo(np.float64).eps
SIGMA_CRIT = (N * abs(MU) * EPS) / np.sqrt(1.0 - N * EPS)
print(f"N={N}, mu={MU:.1e} -> analytical sigma_crit = {SIGMA_CRIT:.6f}")

# Construct 3 exact zero-mean, unit-variance, pairwise-orthogonal base columns
rng = np.random.default_rng(1337)
raw_u = rng.standard_normal((N, 3))
raw_u -= raw_u.mean(axis=0)
U, _, _ = np.linalg.svd(raw_u, full_matrices=False)
U *= np.sqrt(N)
assert np.allclose((U.T @ U) / N, np.eye(3), atol=1e-12)"""),
        md(
            say(
                "## 2　跨过 `σ_crit ≈ 3.775` 的断崖与下游 PCA 劫持\n\n"
                "构造 3 列两两正交的单位特征：第 0 列是毫秒时间戳，第 1、2 列是标准正态信号。分别测试略低于阈值（`std = 3.70`）、"
                "预减偏置后（`offset = 0`）和略高于阈值（`std = 3.85`），并与解析公式 $\\sigma^2 / (\\sigma^2 + 2)$ 独立交叉核对。",
                "## 2　Cross the `σ_crit ≈ 3.775` cliff and watch PCA get hijacked\n\n"
                "We combine one millisecond timestamp column with two pairwise-orthogonal unit-variance signal columns. "
                "Compare just below the cliff (`std = 3.70`), pre-centered (`offset = 0`), and just above (`std = 3.85`), "
                "cross-checking PCA against the exact analytical ratio $\\sigma^2 / (\\sigma^2 + 2)$.",
            )
        ),
        code("""def run_case(std_val, offset):
    X = np.column_stack([offset + std_val * U[:, 0], U[:, 1], U[:, 2]])
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    pc1 = float(PCA(n_components=3).fit(Z).explained_variance_ratio_[0])
    return float(sc.scale_[0]), float(Z[:, 0].std()), pc1

s_low, z_low, pc1_low = run_case(3.70, MU)
s_cen, z_cen, pc1_cen = run_case(3.70, 0.0)
s_hi, z_hi, pc1_hi = run_case(3.85, MU)

# Independent analytical cross-checks
expected_hijack = (3.70 ** 2) / (3.70 ** 2 + 2.0)
assert s_low == 1.0 and abs(z_low - 3.70) < 1e-3
assert abs(z_cen - 1.0) < 1e-6 and abs(z_hi - 1.0) < 1e-6
assert abs(pc1_low - expected_hijack) < 1e-4
assert abs(pc1_cen - 1.0 / 3.0) < 1e-6 and abs(pc1_hi - 1.0 / 3.0) < 1e-6
print(f"below cliff (3.70, raw):   scale_={s_low:.3f}, std(Z0)={z_low:.3f}, PC1={pc1_low:.4%}")
print(f"pre-centered (3.70, 0):    scale_={s_cen:.3f}, std(Z0)={z_cen:.3f}, PC1={pc1_cen:.4%}")
print(f"above cliff (3.85, raw):   scale_={s_hi:.3f}, std(Z0)={z_hi:.3f}, PC1={pc1_hi:.4%}")"""),
        evidence(
            "dict(n=N, crit=round(SIGMA_CRIT, 3), std_below=3.70, std_above=3.85, "
            "z_below=round(z_low, 2), z_above=round(z_hi, 2), "
            "pc1_raw=round(pc1_low, 4), pc1_clean=round(pc1_cen, 4))"
        ),
        claim(
            say(
                "| 实验条件 | 缩放后 `std(Z₀)` | PCA 第一主成分方差占比 |\n|---|---:|---:|\n"
                "| 原始时间戳 (`std = {std_below:.2f} < {crit:.3f}`) | **{z_below:.2f}** | **{pc1_raw:.1%}** |\n"
                "| 预减偏置 (`offset = 0`) | {z_above:.2f} | {pc1_clean:.1%} |\n"
                "| 原始时间戳 (`std = {std_above:.2f} > {crit:.3f}`) | {z_above:.2f} | {pc1_clean:.1%} |",
                "| Condition | Scaled `std(Z₀)` | PCA PC1 variance share |\n|---|---:|---:|\n"
                "| Raw timestamp (`std = {std_below:.2f} < {crit:.3f}`) | **{z_below:.2f}** | **{pc1_raw:.1%}** |\n"
                "| Pre-centered (`offset = 0`) | {z_above:.2f} | {pc1_clean:.1%} |\n"
                "| Raw timestamp (`std = {std_above:.2f} > {crit:.3f}`) | {z_above:.2f} | {pc1_clean:.1%} |",
            ),
            lang=lang,
        ),
        code(
            PLOT_HELPER
            + r"""

_setup_style(LANG)
T = {
    "zh": {
        "left": "StandardScaler 输出标准差的不连续悬崖",
        "right": "对下游 PCA 第一主成分方差占比的劫持",
        "xlab": r"输入列真实标准差 $\sigma$（均值 $\mu = 1.7 \times 10^{12}$）",
        "ylab": r"StandardScaler 输出 $\mathrm{std}(Z_0)$",
        "crit": rf"理论阈值 $\sigma_{{\mathrm{{crit}}}} = {SIGMA_CRIT:.2f}$",
        "unscaled": "未缩放区 (scale_=1)",
        "scaled": "正常缩放区 (std=1)",
        "bars": ["原始 std=3.70\n(跌落悬崖)", "预减偏置\n(offset=0)", "原始 std=3.85\n(跨过阈值)"],
        "pc_x": "PC1 解释方差占比 (%)",
    },
    "en": {
        "left": "Discontinuous cliff in StandardScaler output std",
        "right": "Downstream PCA PC1 variance hijack",
        "xlab": r"Input column true std $\sigma$ (mean $\mu = 1.7 \times 10^{12}$)",
        "ylab": r"StandardScaler output $\mathrm{std}(Z_0)$",
        "crit": rf"Analytical $\sigma_{{\mathrm{{crit}}}} = {SIGMA_CRIT:.2f}$",
        "unscaled": "Unscaled (scale_=1)",
        "scaled": "Scaled (std=1)",
        "bars": ["Raw std=3.70\n(below cliff)", "Pre-centered\n(offset=0)", "Raw std=3.85\n(above cliff)"],
        "pc_x": "PC1 explained variance share (%)",
    },
}[LANG]

grid = np.concatenate([np.linspace(0.5, SIGMA_CRIT - 0.04, 14), np.linspace(SIGMA_CRIT + 0.04, 6.0, 12)])
out_stds = []
for s in grid:
    col = (MU + s * U[:, 0]).reshape(-1, 1)
    out_stds.append(float(StandardScaler().fit_transform(col).std()))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.4), layout="constrained")
mask = grid < SIGMA_CRIT
ax1.plot(grid[mask], np.array(out_stds)[mask], "o-", color="#D55E00", lw=2.2, ms=4.5, label=T["unscaled"])
ax1.plot(grid[~mask], np.array(out_stds)[~mask], "s-", color="#009E73", lw=2.2, ms=4.5, label=T["scaled"])
ax1.axvline(SIGMA_CRIT, color="#222222", ls="--", lw=1.4, label=T["crit"])
ax1.set_title(T["left"], loc="left", weight="bold", pad=8)
ax1.set_xlabel(T["xlab"])
ax1.set_ylabel(T["ylab"])
ax1.set_ylim(0, 4.4)
ax1.grid(axis="y", color="#E2E2E2", lw=0.7)
ax1.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, loc="upper left", fontsize=8.5)

vals = [pc1_low * 100, pc1_cen * 100, pc1_hi * 100]
bars = ax2.barh(T["bars"], vals, height=0.52, color=["#D55E00", "#009E73", "#0072B2"])
ax2.invert_yaxis()
ax2.set_title(T["right"], loc="left", weight="bold", pad=8)
ax2.set_xlabel(T["pc_x"])
ax2.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], padding=5, weight="bold")
ax2.set_xlim(0, 105)
assert ax1.get_title(loc="left") == T["left"]
_show_checked(fig)"""
        ),
        md(
            say(
                "## 3　试一试：修改偏置或标准差验证理论阈值\n\n"
                "把下面的 `offset` 改成 `0.0`（或 `1e9`），或者把 `true_std` 改成 `5.0` 再运行。"
                "自检对任意参数都会核对 `StandardScaler` 的实际缩放行为是否与理论公式 $\\sigma_{\\text{crit}}$ 一致。",
                "## 3　Try it: vary offset or std against the analytical threshold\n\n"
                "Edit `offset` (e.g. `0.0` or `1e9`) or `true_std` (e.g. `5.0`) below and re-run. "
                "The self-check verifies `StandardScaler.scale_[0]` against the analytical threshold for any non-boundary edit.",
            )
        ),
        exercise(
            """offset = 1.7e12
true_std = 3.70
crit = (N * abs(offset) * EPS) / np.sqrt(1.0 - N * EPS)
col = (offset + true_std * U[:, 0]).reshape(-1, 1)
sc = StandardScaler().fit(col)
z_std = float(sc.transform(col).std())
if abs(true_std - crit) > 0.05:
    if true_std < crit:
        assert sc.scale_[0] == 1.0
    else:
        assert abs(z_std - 1.0) < 1e-4
print(f"offset={offset:.1e}, true_std={true_std:.2f}, crit={crit:.4f} -> scale_={sc.scale_[0]:.3f}, std(Z)={z_std:.3f}")""",
            try_values=[
                {"offset": 0.0, "true_std": 3.70},
                {"offset": 1.7e12, "true_std": 5.0},
            ],
        ),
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
        [],
        True,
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
        "NumPy, Matplotlib",
        [],
        True,
    ),
    (
        "C",
        "pypa/packaging",
        "src/packaging",
        [],
        "LICENSE.BSD",
        packaging,
        "packaging==24.2, Matplotlib",
        ["packaging==24.2"],
        False,
    ),
    (
        "D",
        "scikit-learn/scikit-learn",
        "sklearn/preprocessing",
        [],
        "",
        sklearn_scaler,
        "NumPy, scikit-learn==1.6.1, Matplotlib",
        ["scikit-learn==1.6.1"],
        False,
    ),
]


def generate(root, out):
    out.mkdir(parents=True, exist_ok=False)
    for key, repo, folder, files, license_file, author, deps, pip_pkgs, embed in PROJECTS:
        if key == "D":
            rev_label = "1.6.1"
            link = f"https://github.com/{repo}/tree/1.6.1/{folder}"
            text = ""
            license_text = SKLEARN_LICENSE
        else:
            checkout = source(root, key)
            rev_label = REVISIONS[key][:9]
            link = f"https://github.com/{repo}/tree/{REVISIONS[key]}/{folder}"
            text = slices(checkout / folder, files) if embed else ""
            license_text = (checkout / license_file).read_text(encoding="utf-8")
        pair = []
        for lang in ("zh", "en"):

            def say(zh, en, lang=lang):
                return zh if lang == "zh" else en

            cells = author(lang, say)
            if embed:
                info = (
                    say("源码依据与运行环境", "Source & environment")
                    + f" · [{repo} @ {rev_label}]({link})"
                    + f" · Python 3.11+, IPython, {deps}"
                    + say("，系统需具备中文字体（Linux 可安装 `fonts-noto-cjk`）", "")
                    + "\n\n"
                    + say(
                        f"内嵌最小核心定义（`{', '.join(files)}`），合并到同一命名空间，支持完全离线运行。",
                        f"Minimal core definitions (`{', '.join(files)}`) embedded verbatim for offline runs.",
                    )
                )
                header_cells = [
                    md(info),
                    code(_colab_setup(pip_pkgs, cjk=True)),
                    locale_cell(lang),
                    code(
                        text,
                        metadata={
                            "jupyter": {"source_hidden": True},
                            "r2n": {"role": "slice"},
                        },
                    ),
                ]
            else:
                pkg_label = "scikit-learn" if key == "D" else "packaging"
                info = (
                    say("源码依据与运行环境", "Source & environment")
                    + f" · [{repo} @ {rev_label}]({link})"
                    + f" · Python 3.11+, IPython, {deps}"
                    + say("，系统需具备中文字体（Linux 可安装 `fonts-noto-cjk`）", "")
                    + "\n\n"
                    + say(
                        f"直接导入已安装的 `{pkg_label}` 库（Colab 环境下首格自动确保指定版本），避免冗长源码墙。",
                        f"Imports the installed `{pkg_label}` library directly (Colab setup cell ensures the pinned version automatically).",
                    )
                )
                header_cells = [
                    md(info),
                    code(_colab_setup(pip_pkgs, cjk=True)),
                    locale_cell(lang),
                ]
            cells[1:1] = header_cells
            cells.append(
                md(
                    "### "
                    + say("上游许可", "Upstream license")
                    + "\n\n```text\n"
                    + license_text
                    + "\n```"
                )
            )
            doc = build(cells, cold=True, require_claims=True)
            req_deps = [d.strip() for d in deps.split(",") if d.strip()]
            doc.metadata["r2n_deps"] = {"required": req_deps, "optional": []}
            pair.append(doc)
            file = out / f"{author.__name__}.{lang}.ipynb"
            nb.write(doc, file)
            print(file, flush=True)
        check_pair(*pair)
        pngs = [
            o.data["image/png"]
            for cell in pair[1].cells
            for o in cell.get("outputs", [])
            if "image/png" in o.get("data", {})
        ]
        preview_names = {
            "A": "one-step.png",
            "B": "ruptures-counterexample.png",
            "C": "packaging-filter.png",
            "D": "sklearn-cliff.png",
        }
        if pngs:
            (out / preview_names[key]).write_bytes(base64.b64decode(pngs[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, help="parent of A/source, B/source and C/source"
    )
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    generate(args.root, args.out)

#!/usr/bin/env python3
"""Build the bilingual Volume 01 (denoising) notebook pair.

Shared cell specifications; two locales rendered from one string catalog.
Run with the project environment first on PATH (see examples/README.md).
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np

from _common import (
    NB_DIR,
    GUARD_SOURCE,
    SETUP_SOURCE_COMMON,
    VerifiedValueRegistry,
    assert_close_sequence,
    assert_equal_sequence,
    assert_same_shape,
    check_pair_specs,
    code_cell,
    colab_badge,
    execute_and_save,
    json_payload_cell,
    load_frozen,
    md_cell,
    numeric_token_sequence,
    npz_payload_cell,
    palette_source,
    plot_style_source,
    provenance_md,
    repo_slice,
    slice_provenance_rows,
)
from toyreg import denoise as tr_denoise
from toyreg import evaluate as tr_evaluate
from toyreg import pipeline as tr_pipeline

VOL = "01_denoise"
FILENAMES = {"zh": "01_denoise.zh.ipynb", "en": "01_denoise.en.ipynb"}


def f6(value: float) -> str:
    return f"{value:.6f}"


def build() -> None:
    frozen = load_frozen()
    res = frozen["results"]
    noisy = frozen["noisy"]
    clean = frozen["clean"]

    # ---------------- Build-time recomputation assertions ----------------
    fs_hz = res["signal"]["fs_hz"]
    body = res["denoise"]["full"]
    configs = {
        "moving_average_default": {"method": "moving_average", "ma_window": 5},
        "savgol_default": {"method": "savgol", "savgol_window": 11,
                           "savgol_polyorder": 2},
        "savgol_research": res["calibers"]["research"]["denoise"],
        "wavelet_soft_research": {
            "method": "wavelet", "wavelet_level": 3, "wavelet_scale": 0.5,
            "experimental_cycle_spinning": False},
        "wavelet_soft_cycle_spinning_experimental":
            res["calibers"]["experimental_ablation"]["denoise"],
    }
    verified_full = {}
    for key, cfg in configs.items():
        den = tr_pipeline.denoise_with_config(noisy, cfg)
        snr_den = tr_evaluate.snr_db(den, clean)
        snr_imp = tr_evaluate.snr_improvement_db(den, noisy, clean)
        assert abs(snr_den - body[key]["snr_denoised_db"]) < 1e-9, key
        assert abs(snr_imp - body[key]["snr_improvement_db"]) < 1e-9, key
        assert den.shape == noisy.shape and np.all(np.isfinite(den)), key
        verified_full[key] = {
            "snr_denoised_db": float(snr_den),
            "snr_improvement_db": float(snr_imp),
        }
    base_snr = tr_evaluate.snr_db(noisy, clean)
    assert abs(base_snr - res["denoise"]["base_snr_db"]) < 1e-9

    cw = res["chain"]["window"]
    assert isinstance(cw["i0"], int) and isinstance(cw["i1"], int)
    assert float(cw["start_s"]) == 7.0 and float(cw["end_s"]) == 9.0
    assert cw["i0"] == 7000 and cw["i1"] == 9000 and cw["n_samples"] == 2000
    assert cw["n_samples"] == cw["i1"] - cw["i0"]
    assert cw["i0"] == int(round(float(cw["start_s"]) * float(fs_hz)))
    assert cw["i1"] == int(round(float(cw["end_s"]) * float(fs_hz)))
    assert (float(cw["end_s"]) - float(cw["start_s"])) * float(fs_hz) == float(cw["n_samples"])
    raw_w = noisy[cw["i0"]:cw["i1"]]
    clean_w = clean[cw["i0"]:cw["i1"]]
    assert tr_pipeline.array_sha256(raw_w) == cw["raw_sha256"]
    assert tr_pipeline.array_sha256(clean_w) == cw["clean_sha256"]
    den_w = tr_pipeline.denoise_with_config(
        raw_w, res["calibers"]["research"]["denoise"])
    chain_exp = res["chain"]["denoise"]
    chain_live = {
        "snr_noisy_db": float(tr_evaluate.snr_db(raw_w, clean_w)),
        "snr_denoised_db": float(tr_evaluate.snr_db(den_w, clean_w)),
        "snr_improvement_db": float(
            tr_evaluate.snr_improvement_db(den_w, raw_w, clean_w)),
    }
    assert abs(chain_live["snr_noisy_db"] - chain_exp["snr_noisy_db"]) < 1e-9
    assert abs(chain_live["snr_denoised_db"] - chain_exp["snr_denoised_db"]) < 1e-9
    assert abs(chain_live["snr_improvement_db"]
               - chain_exp["snr_improvement_db"]) < 1e-9
    # Freeze independent expected values before any rendering/mutation stage.
    expected_full_snapshot = copy.deepcopy(verified_full)
    expected_ref_imp_snapshot = float(
        expected_full_snapshot["savgol_research"]["snr_improvement_db"])
    expected_chain_live_snapshot = copy.deepcopy(chain_live)
    expected_base_snr_snapshot = float(base_snr)
    den_full = tr_pipeline.denoise_with_config(
        noisy, res["calibers"]["research"]["denoise"])
    diff_w = np.abs(den_w - den_full[cw["i0"]:cw["i1"]])
    n_boundary_diff = int(np.sum(diff_w > 1e-12))
    assert n_boundary_diff == 14, n_boundary_diff
    boundary_max = float(diff_w.max())
    assert abs(boundary_max - 0.285224) < 1e-6, boundary_max
    edge_margin = 7
    _seg_a = den_w[edge_margin:cw["n_samples"] - edge_margin]
    _seg_b = den_full[cw["i0"] + edge_margin:cw["i1"] - edge_margin]
    assert_same_shape(_seg_a, _seg_b, "chain.interior")
    assert_equal_sequence(_seg_a, _seg_b, "chain.interior")
    full_slice_imp = tr_evaluate.snr_improvement_db(
        den_full[cw["i0"]:cw["i1"]], raw_w, clean_w)
    assert abs(full_slice_imp - 7.988310) < 1e-6, full_slice_imp

    # Frozen-record noise-scale statistics used in the zero-centred scale note.
    _, details_full = tr_denoise._haar_forward(noisy, 3)
    d1_full = details_full[0]
    med_abs_d1 = float(np.median(np.abs(d1_full)))
    mad_about_median = float(np.median(np.abs(d1_full - np.median(d1_full))))
    assert abs(med_abs_d1 - 0.372550) < 1e-6, med_abs_d1
    assert abs(mad_about_median - 0.371178) < 1e-6, mad_about_median

    frontend = res["detect"]["frontend_hash"]
    assert frontend["T1_equals_T2"] and frontend["T1"] == frontend["T2"]
    assert frontend["T0"] != frontend["T1"]
    den_t1 = tr_pipeline.denoise_with_config(noisy, res["tier_metadata"]["T1"]["denoise"])
    den_t2 = tr_pipeline.denoise_with_config(noisy, res["tier_metadata"]["T2"]["denoise"])
    den_t0 = tr_pipeline.denoise_with_config(noisy, res["tier_metadata"]["T0"]["denoise"])
    assert_same_shape(den_t1, den_t2, "tiers.T1_T2")
    assert_equal_sequence(den_t1, den_t2, "tiers.T1_T2")
    assert tr_pipeline.array_sha256(den_t1) == tr_pipeline.array_sha256(den_t2)
    assert tr_pipeline.array_sha256(den_t0) != tr_pipeline.array_sha256(den_t1)

    # ---------------- Source slices --------------------------------------
    slices = {
        "snr_db": repo_slice("evaluate.py", "snr_db"),
        "snr_improvement_db": repo_slice("evaluate.py", "snr_improvement_db"),
        "moving_average": repo_slice("denoise.py", "moving_average"),
        "savgol_denoise": repo_slice("denoise.py", "savgol_denoise"),
        "_haar_forward": repo_slice("denoise.py", "_haar_forward"),
        "_haar_inverse": repo_slice("denoise.py", "_haar_inverse"),
        "_wavelet_soft_core": repo_slice("denoise.py", "_wavelet_soft_core"),
        "wavelet_soft_threshold": repo_slice("denoise.py", "wavelet_soft_threshold"),
        "denoise_with_config": repo_slice("pipeline.py", "denoise_with_config"),
        "array_sha256": repo_slice("pipeline.py", "array_sha256"),
        "diff_metadata": repo_slice("pipeline.py", "diff_metadata"),
    }

    payload_obj = {
        "expected": {
            "signal": res["signal"],
            "base_snr_db": res["denoise"]["base_snr_db"],
            "denoise_full": res["denoise"]["full"],
            "events": res["events"],
            "chain_window": res["chain"]["window"],
            "chain_denoise": res["chain"]["denoise"],
            "tier_metadata": res["tier_metadata"],
            "metadata_diff": res["metadata_diff"],
            "frontend_hash": res["detect"]["frontend_hash"],
        },
        "calibers": res["calibers"],
    }
    payload_src, payload_sha = json_payload_cell(payload_obj)
    npz_src = npz_payload_cell(frozen["npz_bytes"], frozen["npz_sha256"])

    # ---------------- Numbers used in prose/tables -----------------------
    imp_ma = body["moving_average_default"]["snr_improvement_db"]
    imp_sg_def = body["savgol_default"]["snr_improvement_db"]
    imp_sg_res = body["savgol_research"]["snr_improvement_db"]
    imp_wav = body["wavelet_soft_research"]["snr_improvement_db"]
    imp_cs = body["wavelet_soft_cycle_spinning_experimental"]["snr_improvement_db"]
    chain_imp = chain_exp["snr_improvement_db"]
    s = res["signal"]

    # ---------------- Shared cell specs ----------------------------------
    specs: list[dict] = []

    def _normalize_md(text: str) -> str:
        # Five LaTeX blocks were authored with doubled braces; collapse runs once
        # so the emitted markdown contains single-brace LaTeX.
        if "{{" in text:
            text = re.sub(r"\{+", lambda m: "{" * ((len(m.group(0)) + 1) // 2), text)
            text = re.sub(r"\}+", lambda m: "}" * ((len(m.group(0)) + 1) // 2), text)
        return text

    def md_pair(zh: str, en: str) -> None:
        specs.append({"kind": "md", "role": "md",
                      "zh": _normalize_md(zh), "en": _normalize_md(en)})

    def code_shared(role: str, src: str, hidden: bool = False) -> None:
        specs.append({"kind": "code", "role": role, "zh": src, "en": src,
                      "hidden": hidden})

    def code_pair(role: str, zh: str, en: str) -> None:
        specs.append({"kind": "code", "role": role, "zh": zh, "en": en,
                      "hidden": False})

    def slice_block(key: str) -> None:
        info = slices[key]
        md_pair(provenance_md(info, "zh"), provenance_md(info, "en"))
        code_shared("slice", info["source"])

    # ---------------- Header ---------------------------------------------
    md_pair(
        f"""# 01 合成猝发信号去噪：移动平均、Savitzky–Golay 滤波与小波软阈值

{colab_badge(FILENAMES["zh"])}

**双语版本**：本册同时提供中文版与英文版（[English version](01_denoise.en.ipynb)）；两版共享同一数据、代码切片、断言与数值，仅叙述语言不同。

**摘要** 本册在完全合成的 12 s 信号（采样率 1 kHz，含 16 个猝发事件（burst events），固定随机种子 `{s['seed']}`）上，以已知的干净参考信号为基准评估去噪（denoising）方法。在完整记录上（含噪信噪比（signal-to-noise ratio, SNR）为 {f6(base_snr)} dB），研究执行路径（research execution path）的 Savitzky–Golay 滤波（W=15，p=3）将信噪比提升（SNR improvement）{f6(imp_sg_res)} dB，库默认执行路径（library default execution path）的移动平均（moving average，W=5）提升 {f6(imp_ma)} dB；以函数默认参数（function-default parameters）显式调用的 Savitzky–Golay（W=11，p=2）受控变体（controlled variant）提升 {f6(imp_sg_def)} dB；采用研究参数的 Haar 小波软阈值（wavelet soft-thresholding）受控变体提升 {f6(imp_wav)} dB。需显式开启的实验特性（opt-in experimental features）中的循环平移（cycle spinning）平移不变变体达到 {f6(imp_cs)} dB，但它既不属于库默认执行路径，也不属于研究执行路径。在 [7.0, 9.0) s 链式片段（chain excerpt）上，窗口内局部 Savitzky–Golay 去噪的信噪比提升为 {f6(chain_imp)} dB。全部结果属于探索性合成证据；完整记录与片段两种评测协议分别报告。""",
        f"""# 01 Denoising of Synthetic Burst Signals: Moving Average, Savitzky–Golay, and Wavelet Soft Thresholding

{colab_badge(FILENAMES["en"])}

**Bilingual editions.** This volume is available in English and Chinese ([中文版](01_denoise.zh.ipynb)); both editions share the same data, code slices, assertions, and numbers, differing only in narrative language.

**Abstract.** This volume evaluates denoising on a fully synthetic 12 s signal (1 kHz, 16 burst events, fixed seed `{s['seed']}`) against a known clean reference. On the full record (noisy SNR {f6(base_snr)} dB), the research execution path's Savitzky–Golay filter (W=15, p=3) raises SNR by {f6(imp_sg_res)} dB, the library default execution path's moving average (W=5) by {f6(imp_ma)} dB, a controlled variant calling Savitzky–Golay with its function-default parameters (W=11, p=2) by {f6(imp_sg_def)} dB, and a controlled variant applying Haar wavelet soft-thresholding with research parameters by {f6(imp_wav)} dB. An opt-in experimental translation-invariant variant (cycle spinning) reaches {f6(imp_cs)} dB but belongs to neither the library default nor the research execution path. On the [7.0, 9.0) s chain excerpt, window-local Savitzky–Golay denoising improves SNR by {f6(chain_imp)} dB. All results are exploratory synthetic evidence; full-record and excerpt protocols are reported separately.""",
    )
    md_pair(
        """**本册导读** 第 1 节给出任务、符号表（表 1.1）与相关工作；第 2 节按“动机→编号公式→代码→设计说明”的顺序介绍三类去噪方法与五种评估配置（含实验变体），以及配置分发、哈希比较与元数据差异工具，并给出合理性检查；第 3 节说明数据来源、评测协议、五层配置标注（表 3.1）与跨平台运行方式；第 4 节报告完整记录与链式片段结果（表 4.1、表 4.2，图 4.1、图 4.2）；第 5 节给出历史层级（historical tiers）与受控消融（表 5.1、表 5.2）；第 6–7 节讨论局限并总结；文末给出经核验的参考文献与可复现性附录。运行环境速览：默认 CPU，NumPy/SciPy/Matplotlib 即 Colab 预装依赖，整册可在数秒内离线重跑（详见 3.4 节）。""",
        """**Volume roadmap.** Section 1 states the task, the notation table (Table 1.1), and related work; Section 2 presents three denoising method families and five evaluated configurations (including the experimental variant), plus configuration dispatch, hashing, and metadata-diff helpers in motivation → numbered equation → code → notes order, followed by sanity checks; Section 3 documents data provenance, the evaluation protocol, the five configuration layers (Table 3.1), and cross-platform execution; Section 4 reports full-record and chain-excerpt results (Table 4.1, Table 4.2, Figure 4.1, Figure 4.2); Section 5 gives historical tiers and controlled ablations (Table 5.1, Table 5.2); Sections 6–7 discuss limitations and conclude; verified references and a reproducibility appendix close the volume. Environment quick view: CPU default, NumPy/SciPy/Matplotlib as preinstalled in Colab, full offline re-run in seconds (see Section 3.4).""",
    )
    code_shared("guard", GUARD_SOURCE)

    # ---------------- Section 1 ------------------------------------------
    md_pair(
        f"""## 1 引言与问题定义

### 1.1 形式化任务

给定长度为 $N={s['n_samples']}$ 的离散观测信号 $x[n]$ 与采样率 $f_s={fs_hz:.0f}$ Hz，去噪器输出与输入等长的估计 $d[n]$。评测以同长度干净参考信号 $s[n]$ 为基准，目标是在保持事件波形形态的前提下提高信噪比。表 1.1 列出本册使用的符号及其与代码变量的对应关系。

**表 1.1.** 本册符号表；代码变量与实现中的命名一致。

| 符号 | 含义 | 代码变量 |
|---|---|---|
| $x[n]$ | 含噪输入信号 | `noisy`, `x` |
| $s[n]$ | 干净参考信号 | `clean`, `reference` |
| $\\varepsilon[n]$ | 加性噪声 | `noisy - clean` |
| $d[n]$ | 去噪输出 | `denoised`, `den_w` |
| $N,\\ f_s$ | 采样点数与采样率 | `n_samples`, `fs_hz` |
| $W$ | 平滑窗口长度（采样点） | `window`, `ma_window` |
| $L,\\ c$ | Haar 分解层数与阈值缩放系数 | `level`, `threshold_scale` |
| $\\hat{{\\sigma}},\\ \\lambda$ | 噪声尺度估计与软阈值 | `sigma_hat`, `threshold` |
| $\\mathrm{{SNR}},\\ \\Delta\\mathrm{{SNR}}$ | 信噪比与信噪比提升（dB） | `snr_db`, `snr_improvement_db` |

### 1.2 相关工作

Savitzky 与 Golay 提出以局部最小二乘多项式逼近已排序数据并给出平滑与求导的卷积系数（Savitzky & Golay, 1964），该思想构成了 Savitzky–Golay 滤波器的基础；本册通过 SciPy 的 `savgol_filter` 实现该滤波器（Virtanen et al., 2020）。小波阈值去噪方面，Donoho 与 Johnstone 分析了小波系数收缩的空间自适应性（Donoho & Johnstone, 1994），Donoho 进一步系统研究了软阈值收缩（Donoho, 1995）；Coifman 与 Donoho 提出以循环平移平均近似平移不变去噪（Coifman & Donoho, 1995）。信号与特征均以 NumPy 数组表示（Harris et al., 2020）。移动平均作为经典平滑基线无需外部文献支撑。

### 1.3 本册贡献

1. 在同一冻结合成记录上，按五层配置标注（函数默认参数、库默认执行路径、研究执行路径、受控变体与诊断实验（diagnostic experiments））重算并断言移动平均、Savitzky–Golay 与小波软阈值的信噪比表现。
2. 将需显式开启的实验性循环平移变体与默认路径明确区分，并在消融中报告其增益与代价。
3. 给出 [7.0, 9.0) s 链式片段的窗口内去噪协议，并通过同一运行内的前端输出哈希与元数据差异为第 2、3 卷的层级对比提供可验证接口。""",
        f"""## 1 Introduction and Problem Definition

### 1.1 Formal task

Given a discrete observation $x[n]$ of length $N={s['n_samples']}$ and sampling rate $f_s={fs_hz:.0f}$ Hz, a denoiser outputs an estimate $d[n]$ of the same length. Evaluation uses the same-length clean reference $s[n]$ and asks for higher signal-to-noise ratio while preserving event waveform shape. Table 1.1 lists the notation and its mapping to code variables.

**Table 1.1.** Notation used in this volume; code variables match the implementation names.

| Symbol | Meaning | Code variable |
|---|---|---|
| $x[n]$ | Noisy input signal | `noisy`, `x` |
| $s[n]$ | Clean reference signal | `clean`, `reference` |
| $\\varepsilon[n]$ | Additive noise | `noisy - clean` |
| $d[n]$ | Denoised output | `denoised`, `den_w` |
| $N,\\ f_s$ | Sample count and sampling rate | `n_samples`, `fs_hz` |
| $W$ | Smoothing window length (samples) | `window`, `ma_window` |
| $L,\\ c$ | Haar level and threshold scale | `level`, `threshold_scale` |
| $\\hat{{\\sigma}},\\ \\lambda$ | Noise-scale estimate and soft threshold | `sigma_hat`, `threshold` |
| $\\mathrm{{SNR}},\\ \\Delta\\mathrm{{SNR}}$ | SNR and SNR improvement (dB) | `snr_db`, `snr_improvement_db` |

### 1.2 Relation to prior methods

Savitzky and Golay proposed approximating ordered data by local least-squares polynomials and tabulated convolution coefficients for smoothing and differentiation (Savitzky & Golay, 1964); this idea underlies the Savitzky–Golay filter, implemented here via SciPy's `savgol_filter` (Virtanen et al., 2020). For wavelet thresholding, Donoho and Johnstone analysed the spatial adaptivity of wavelet coefficient shrinkage (Donoho & Johnstone, 1994), and Donoho studied soft-thresholding in detail (Donoho, 1995); Coifman and Donoho introduced cycle-spinning averages to approximate translation-invariant denoising (Coifman & Donoho, 1995). Signals and features are represented as NumPy arrays (Harris et al., 2020). The moving average is a classical smoothing baseline and needs no external citation.

### 1.3 Contributions

1. Recompute and assert the SNR behaviour of moving average, Savitzky–Golay, and wavelet soft thresholding on one frozen synthetic record under five configuration layers (function defaults, library default execution path, research execution path, controlled variants, and diagnostic experiments).
2. Separate the opt-in experimental cycle-spinning variant from default paths and report its gain and cost in the ablation.
3. Define a window-local denoising protocol for the [7.0, 9.0) s chain excerpt and expose same-run front-end hash and metadata-diff interfaces for the tier comparisons of Volumes 02 and 03.""",
    )
    md_pair(
        """**为什么先固定配置层级** 去噪模块同时存在函数签名默认参数、库默认执行路径、研究执行路径、受控变体与需显式开启的实验开关。若不在正文与表格中逐一标注，读者容易把函数默认参数误当作库默认执行路径，或把需显式开启的特性误当作默认行为。本册在 3.3 节以表 3.1 列出五层配置标注，并在第 4、5 节按配置分行报告。""",
        """**Why configuration layers are fixed first.** The denoising module combines function-signature defaults, the library default execution path, the research execution path, controlled variants, and an opt-in experimental switch. Without explicit labels, readers may mistake function defaults for the library default path, or mistake an opt-in feature for default behaviour. Section 3.3 lists the five layers in Table 3.1, and Sections 4–5 report results separately by layer.""",
    )

    # ---------------- Setup / style / data --------------------------------
    setup_src = SETUP_SOURCE_COMMON + "\nfrom scipy.signal import savgol_filter\n"
    code_shared("setup", setup_src)
    code_shared("style", plot_style_source())
    code_shared("palette", palette_source())
    code_shared("data_payload", payload_src, hidden=True)
    code_shared("data_payload", npz_src, hidden=True)
    code_shared("data", """\
# Data contract: shapes, finiteness, and SHA-256 digests of embedded arrays.
def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype="<f8")).tobytes()).hexdigest()

EXPECTED = PAYLOAD["expected"]
S = EXPECTED["signal"]
FS_HZ = float(S["fs_hz"])
NOISY_SHA256 = _digest(NOISY)
CLEAN_SHA256 = _digest(CLEAN)
assert NOISY.shape == (S["n_samples"],) and CLEAN.shape == (S["n_samples"],)
assert np.all(np.isfinite(NOISY)) and np.all(np.isfinite(CLEAN))
assert NOISY_SHA256 == S["noisy_sha256"] and CLEAN_SHA256 == S["clean_sha256"]
print(f"[data] n_samples={NOISY.shape[0]} fs_hz={S['fs_hz']:.1f} duration_s={S['duration_s']:.1f} seed={S['seed']} n_events={S['n_events']} noisy_sha256={NOISY_SHA256} clean_sha256={CLEAN_SHA256} payload_sha256={PAYLOAD_SHA256}")""")

    # ---------------- Section 2 ------------------------------------------
    md_pair(
        """## 2 方法

### 2.1 信号模型与评测指标

去噪评测建立在加性噪声模型之上：观测信号由干净分量与零均值噪声叠加而成（式 (1)）。在已知 $s[n]$ 的条件下，以分贝表示的信噪比定义见式 (2)，去噪器相对于含噪输入的信噪比提升定义见式 (3)。两式均以均方误差为基础，因此对瞬态事件的幅值衰减与噪声抑制同样敏感；这一点在第 6 节讨论。

$$x[n] = s[n] + \\varepsilon[n], \\qquad n = 0,\\ldots,N-1.\\tag{1}$$

$$\\mathrm{SNR}(x, s) = 10\\log_{{10}}\\frac{{\\frac{{1}}{{N}}\\sum_{{n=0}}^{{N-1}} s[n]^2}}{{\\frac{{1}}{{N}}\\sum_{{n=0}}^{{N-1}} (x[n]-s[n])^2}}\\quad\\text{{(dB)}}.\\tag{2}$$

$$\\Delta\\mathrm{SNR}(d, x, s) = 10\\log_{{10}}\\frac{{\\sum_{{n=0}}^{{N-1}} (x[n]-s[n])^2}}{{\\sum_{{n=0}}^{{N-1}} (d[n]-s[n])^2}} = \\mathrm{{SNR}}(d, s) - \\mathrm{{SNR}}(x, s).\\tag{3}$$

式 (2) 与式 (3) 的实现分别由仓库函数 `snr_db` 与 `snr_improvement_db` 给出。""",
        """## 2 Method

### 2.1 Signal model and evaluation metrics

Denoising evaluation builds on the additive-noise model: the observation is a clean component plus zero-mean noise (Eq. (1)). Given the clean reference $s[n]$, the signal-to-noise ratio in decibels is defined in Eq. (2), and the SNR gain of a denoiser over the noisy input is defined in Eq. (3). Both expressions are based on mean squared error and are therefore equally sensitive to noise suppression and to attenuation of transient amplitudes; Section 6 discusses this property.

$$x[n] = s[n] + \\varepsilon[n], \\qquad n = 0,\\ldots,N-1.\\tag{1}$$

$$\\mathrm{SNR}(x, s) = 10\\log_{{10}}\\frac{{\\frac{{1}}{{N}}\\sum_{{n=0}}^{{N-1}} s[n]^2}}{{\\frac{{1}}{{N}}\\sum_{{n=0}}^{{N-1}} (x[n]-s[n])^2}}\\quad\\text{{(dB)}}.\\tag{2}$$

$$\\Delta\\mathrm{SNR}(d, x, s) = 10\\log_{{10}}\\frac{{\\sum_{{n=0}}^{{N-1}} (x[n]-s[n])^2}}{{\\sum_{{n=0}}^{{N-1}} (d[n]-s[n])^2}} = \\mathrm{{SNR}}(d, s) - \\mathrm{{SNR}}(x, s).\\tag{3}$$

Equations (2) and (3) are implemented by the repository functions `snr_db` and `snr_improvement_db`, respectively.""",
    )
    slice_block("snr_db")
    slice_block("snr_improvement_db")
    md_pair(
        """上述两个函数以 `float64` 累加平方误差并返回 Python 浮点数，使不同平台上的结果只依赖数值库版本而不依赖整数溢出或单精度舍入。""",
        """Both functions accumulate squared errors in `float64` and return Python floats, so results depend only on numerical library versions rather than integer overflow or single-precision rounding.""",
    )

    md_pair(
        """### 2.2 移动平均平滑

移动平均（moving average）以窗口内等权平均抑制高频噪声，是最简单的有限冲激响应低通滤波器。设窗口长度 $W$ 为正奇数，边界采用反射填充 $x_{\\mathrm{pad}}$，则输出为式 (4)。在零均值白噪声假设下，窗口平均可将噪声方差降低约 $W$ 倍，但同样会平滑与窗口尺度相当的瞬态猝发。

$$d[n] = \\frac{1}{W} \\sum_{k=-(W-1)/2}^{(W-1)/2} x_{\\mathrm{pad}}[n+k].\\tag{4}$$

仓库函数 `moving_average` 的函数默认参数为 $W=5$；库默认执行路径选择该方法，研究执行路径不调用它。""",
        """### 2.2 Moving-average smoothing

The moving average suppresses high-frequency noise by equal-weight averaging inside a window and is the simplest finite-impulse-response low-pass filter. For odd window length $W$ and reflect-padded boundary $x_{\\mathrm{pad}}$, the output is given by Eq. (4). Under zero-mean white noise the window average reduces noise variance by approximately a factor of $W$, but it also smooths transient bursts on the scale of the window.

$$d[n] = \\frac{1}{W} \\sum_{k=-(W-1)/2}^{(W-1)/2} x_{\\mathrm{pad}}[n+k].\\tag{4}$$

The function-default parameter of `moving_average` is $W=5$; the library default execution path selects this method, while the research execution path does not call it.""",
    )
    slice_block("moving_average")
    md_pair(
        """设计说明：窗口长度必须为奇数；两端采用反射填充而非零填充，避免在记录边界引入人为阶跃。库默认执行路径选择该方法，研究执行路径不调用它，移动平均只作为库默认路径与受控变体基线出现在结果表中。""",
        """Design notes: the window length must be odd; reflect padding rather than zero padding avoids artificial steps at record boundaries. The library default execution path selects this method, the research execution path does not call it, and the moving average appears in the tables only as the library-default path and a controlled-variant baseline.""",
    )

    md_pair(
        """### 2.3 Savitzky–Golay 滤波

当瞬态波形的局部形态比单纯降噪更重要时，可在滑动窗口内拟合低阶多项式并取中心点取值，如式 (5) 所示：对每个位置 $n$，在窗口 $j=-m,\\ldots,m$（$W=2m+1$）上最小化平方误差得到多项式 $\\hat{{p}}_n$，输出其常数项。该构造在保持低阶趋势与峰值形态方面优于等权平均（Savitzky & Golay, 1964）。

$$\\hat{{p}}_n = \\arg\\min_{{p \\in \\mathcal{{P}}_q}} \\sum_{{j=-m}}^{{m}} \\left(x[n+j] - p(j)\\right)^2, \\qquad d[n] = \\hat{{p}}_n(0).\\tag{5}$$

仓库函数 `savgol_denoise` 封装 `scipy.signal.savgol_filter`（Virtanen et al., 2020）；其函数默认参数为 $W=11$、$q=2$（`denoise.py:27`），研究执行路径显式传入 $W=15$、$q=3$。库默认执行路径选择移动平均，不调用本函数。""",
        """### 2.3 Savitzky–Golay filtering

When local transient shape matters more than pure noise reduction, one can fit a low-order polynomial inside a sliding window and take its centre value, as in Eq. (5): at each position $n$, a polynomial $\\hat{p}_n$ minimizes the squared error over the window $j=-m,\\ldots,m$ ($W=2m+1$), and the constant term is the output. This construction preserves low-order trends and peak shapes better than equal-weight averaging (Savitzky & Golay, 1964).

$$\\hat{{p}}_n = \\arg\\min_{{p \\in \\mathcal{{P}}_q}} \\sum_{{j=-m}}^{{m}} \\left(x[n+j] - p(j)\\right)^2, \\qquad d[n] = \\hat{{p}}_n(0).\\tag{5}$$

The repository function `savgol_denoise` wraps `scipy.signal.savgol_filter` (Virtanen et al., 2020); its function-default parameters are $W=11$, $q=2$ (`denoise.py:27`), and the research execution path passes $W=15$, $q=3$ explicitly. The library default execution path selects the moving average and does not call this function.""",
    )
    slice_block("savgol_denoise")
    md_pair(
        """设计说明：实现采用 `mode="interp"` 处理记录两端；研究执行路径的 $W=15$、$q=3$ 在降噪与瞬态保留之间折中。$q$ 必须小于 $W$，否则最小二乘问题退化。""",
        """Design notes: the implementation uses `mode="interp"` at record boundaries; the research execution path values $W=15$, $q=3$ balance noise reduction and transient preservation. $q$ must be smaller than $W$ or the least-squares problem degenerates.""",
    )

    md_pair(
        """### 2.4 小波软阈值

小波阈值去噪在变换域按系数幅值收缩，从而在抑制小噪声系数的同时保留大幅瞬态系数。本册采用正交 Haar 变换：一对相邻样本经归一化加减得到近似系数 $a[k]$ 与细节系数 $d^{(1)}[k]$（式 (6)），并对近似系数递归 $L$ 层，得到各层细节系数列表。

$$a[k] = \\frac{x[2k] + x[2k+1]}{\\sqrt{2}}, \\qquad d^{(1)}[k] = \\frac{x[2k+1] - x[2k]}{\\sqrt{2}}.\\tag{6}$$

对各层细节系数施加软阈值算子（式 (7)）；阈值 $\\lambda$ 由最细层细节系数的零中心绝对偏差中位数（zero-centred median absolute deviation）$\\operatorname{median}(|d^{(1)}|)$ 估计噪声尺度 $\\hat{\\sigma}$ 后按式 (8) 计算，其中 $c$ 为阈值缩放系数（Donoho & Johnstone, 1994; Donoho, 1995）。式 (8) 的分母采用源码 `denoise.py:79` 中的精确常数 $0.6744897501960817$，函数文档字符串中的 `0.6745` 是其近似显示值。该估计量不减细节系数自身的中位数，区别于通常的 MAD（中位绝对偏差）：在冻结记录上，$\\operatorname{median}(|d^{(1)}|)=0.372550$，而 $\\operatorname{MAD}=\\operatorname{median}(|d^{(1)}-\\operatorname{median}(d^{(1)})|)=0.371178$。

$$\\mathcal{S}_\\lambda(u) = \\operatorname{sign}(u)\\max(|u|-\\lambda, 0).\\tag{7}$$

$$\\lambda = c\\,\\hat{\\sigma}\\sqrt{2\\ln N}, \\qquad \\hat{\\sigma} = \\frac{\\operatorname{median}(|d^{(1)}|)}{0.6744897501960817}.\\tag{8}$$

仓库函数 `wavelet_soft_threshold` 的函数默认参数与两套配置值均为 $L=3$、$c=0.5$；库默认执行路径选择移动平均（W=5），研究执行路径选择 Savitzky–Golay（W=15，p=3），小波方法只作为受控变体（显式切换方法并采用研究参数）与实验变体评估。此外，函数提供需显式开启的实验性开关 `experimental_cycle_spinning`（默认 `False`）：开启后对输入做 $S=8$ 个循环平移，分别去噪、反平移后取平均（式 (9)），以近似平移不变性（Coifman & Donoho, 1995）。该开关不属于任何默认或研究执行路径；其受控实验结果在第 4 节展示，并在第 5 节消融中汇总。

$$\\bar{d}[n] = \\frac{1}{S}\\sum_{s=0}^{S-1} \\mathcal{T}_{-s}\\!\\left(\\mathcal{D}_{L,c}\\!\\left(\\mathcal{T}_{s}x\\right)\\right)[n], \\qquad S=8.\\tag{9}$$

式 (9) 中 $\\mathcal{T}_s$ 表示循环平移，$\\mathcal{D}_{L,c}$ 表示单次平移下的 Haar 软阈值去噪。函数文档字符串把式 (8) 的尺度估计宽泛地称为 “MAD”，按代码 `median(abs(finest))` 应理解为上述零中心绝对偏差中位数。""",
        """### 2.4 Wavelet soft thresholding

Wavelet thresholding shrinks transform coefficients by magnitude, suppressing small noise coefficients while retaining large transient coefficients. This volume uses the orthonormal Haar transform: a pair of adjacent samples produces approximation coefficient $a[k]$ and detail coefficient $d^{(1)}[k]$ via normalized sum and difference (Eq. (6)), and the approximation is recursively decomposed for $L$ levels, yielding a list of detail arrays.

$$a[k] = \\frac{x[2k] + x[2k+1]}{\\sqrt{2}}, \\qquad d^{(1)}[k] = \\frac{x[2k+1] - x[2k]}{\\sqrt{2}}.\\tag{6}$$

Each detail level is passed through the soft-threshold operator of Eq. (7); the threshold $\\lambda$ is computed from Eq. (8) after estimating the noise scale $\\hat{\\sigma}$ from the zero-centred median absolute deviation of the finest detail coefficients, $\\operatorname{median}(|d^{(1)}|)$, where $c$ is the threshold scale (Donoho & Johnstone, 1994; Donoho, 1995). The denominator of Eq. (8) is the exact constant $0.6744897501960817$ used at `denoise.py:79`; the function docstring prints `0.6745` as its rounded approximation. This estimator does not subtract the median of the detail coefficients and therefore differs from the usual median absolute deviation about the median (MAD): on the frozen record, $\\operatorname{median}(|d^{(1)}|)=0.372550$ whereas $\\operatorname{MAD}=\\operatorname{median}(|d^{(1)}-\\operatorname{median}(d^{(1)})|)=0.371178$.

$$\\mathcal{S}_\\lambda(u) = \\operatorname{sign}(u)\\max(|u|-\\lambda, 0).\\tag{7}$$

$$\\lambda = c\\,\\hat{\\sigma}\\sqrt{2\\ln N}, \\qquad \\hat{\\sigma} = \\frac{\\operatorname{median}(|d^{(1)}|)}{0.6744897501960817}.\\tag{8}$$

The function-default parameters and both configuration values of `wavelet_soft_threshold` are $L=3$, $c=0.5$; the library default execution path selects the moving average (W=5) and the research execution path selects Savitzky–Golay (W=15, p=3), while the wavelet method is evaluated only as a controlled variant (explicit method switch with research parameters) and as an experimental variant. In addition, the function exposes an opt-in experimental switch `experimental_cycle_spinning` (default `False`): when enabled, the input is circularly shifted by $S=8$ offsets, denoised, unshifted, and averaged (Eq. (9)) to approximate translation invariance (Coifman & Donoho, 1995). The switch belongs to no default or research execution path; its controlled experimental result is displayed in Section 4 and summarized in the Section 5 ablation.

$$\\bar{d}[n] = \\frac{1}{S}\\sum_{s=0}^{S-1} \\mathcal{T}_{-s}\\!\\left(\\mathcal{D}_{L,c}\\!\\left(\\mathcal{T}_{s}x\\right)\\right)[n], \\qquad S=8.\\tag{9}$$

Here $\\mathcal{T}_s$ denotes a circular shift and $\\mathcal{D}_{L,c}$ denotes single-shift Haar soft-threshold denoising. The function docstring loosely calls the Eq. (8) scale estimate "MAD"; the code `median(abs(finest))` implements the zero-centred median absolute deviation above.""",
    )
    slice_block("_haar_forward")
    slice_block("_haar_inverse")
    slice_block("_wavelet_soft_core")
    slice_block("wavelet_soft_threshold")
    md_pair(
        """设计说明：输入先反射填充到 $2^L$ 的整数倍再裁剪回原长度；噪声尺度由最细层细节系数的零中心绝对偏差中位数估计（`denoise.py:79-81`），因此对稀疏瞬态不敏感；`experimental_cycle_spinning=True` 使计算量增至 8 倍（平移次数定义见 `denoise.py:109`），属于实验特性，函数默认参数与两套配置值均为 `False`。""",
        """Design notes: the input is reflect-padded to a multiple of $2^L$ and cropped back; the noise scale is estimated by the zero-centred median absolute deviation of the finest detail band (`denoise.py:79-81`) and is therefore insensitive to sparse transients; `experimental_cycle_spinning=True` multiplies computation by 8 (the shift count is defined at `denoise.py:109`) and is an experimental feature, with `False` as the function default and in both configuration dictionaries.""",
    )

    code_pair("teaching", """\
# 验证最细层细节系数的零中心绝对偏差中位数与 MAD 的差异。
_approx_full, _details_full = _haar_forward(NOISY, 3)
_d1 = _details_full[0]
med_abs_d1 = float(np.median(np.abs(_d1)))
mad_about_median = float(np.median(np.abs(_d1 - np.median(_d1))))
assert abs(med_abs_d1 - 0.372550) < 1e-6
assert abs(mad_about_median - 0.371178) < 1e-6
sigma_scale = med_abs_d1 / 0.6744897501960817
print(f"[scale] median_abs_d1={med_abs_d1:.6f} mad_about_median={mad_about_median:.6f} sigma_hat={sigma_scale:.6f} constant=0.6744897501960817")""", """\
# Check the zero-centred median absolute deviation vs the MAD about the median on the finest detail band.
_approx_full, _details_full = _haar_forward(NOISY, 3)
_d1 = _details_full[0]
med_abs_d1 = float(np.median(np.abs(_d1)))
mad_about_median = float(np.median(np.abs(_d1 - np.median(_d1))))
assert abs(med_abs_d1 - 0.372550) < 1e-6
assert abs(mad_about_median - 0.371178) < 1e-6
sigma_scale = med_abs_d1 / 0.6744897501960817
print(f"[scale] median_abs_d1={med_abs_d1:.6f} mad_about_median={mad_about_median:.6f} sigma_hat={sigma_scale:.6f} constant=0.6744897501960817")""")
    md_pair(
        """### 2.5 配置分发、输出哈希与元数据差异

为了在统一接口下比较不同配置，分发函数按配置字典中的 `method` 选择去噪器（式 (10)）。层级对比需要两类可验证操作：一是对输出数组按小端 `float64` 字节序列计算 SHA-256（式 (11)），用于判断同一运行内两个层级的前端输出是否完全相同（冻结输入仍按冻结清单严格校验；跨环境重算结果以数值容差断言）；二是递归比较两个配置字典的叶节点差异（式 (12)），用于从元数据而非记忆构建层级特征矩阵。

$$d = D_\\theta(x), \\qquad \\theta \\in \\{{\\text{{none}}, \\text{{moving\\_average}}, \\text{{savgol}}, \\text{{wavelet}}\\}}.\\tag{10}$$

$$H(a) = \\mathrm{{SHA256}}\\left(\\operatorname{{bytes}}_{{\\mathrm{{float64,le}}}}(a)\\right), \\qquad \\mathbb{{I}}_{{a,b}} = \\mathbb{{1}}\\left[H(a) = H(b)\\right].\\tag{11}$$

$$\\Delta(c_a, c_b) = \\left\\{ \\left(p,\\ c_a[p],\\ c_b[p]\\right) : c_a[p] \\neq c_b[p] \\right\\}.\\tag{12}$$

式 (12) 中的 $p$ 为字典键的路径；仓库函数 `denoise_with_config`、`array_sha256` 与 `diff_metadata` 分别实现式 (10)–(12)。""",
        """### 2.5 Configuration dispatch, output hashing, and metadata diff

To compare configurations under one interface, the dispatch function selects a denoiser by the `method` field of a configuration dictionary (Eq. (10)). Tier comparison requires two verifiable operations: first, SHA-256 over the little-endian `float64` byte sequence of an output array (Eq. (11)), which tests whether two tiers share an identical front-end within the same run (frozen inputs remain strictly manifest-checked; recomputed results across environments are asserted with numerical tolerances); second, recursive leaf-level comparison of two configuration dictionaries (Eq. (12)), which builds the tier feature matrix from metadata rather than recall.

$$d = D_\\theta(x), \\qquad \\theta \\in \\{{\\text{{none}}, \\text{{moving\\_average}}, \\text{{savgol}}, \\text{{wavelet}}\\}}.\\tag{10}$$

$$H(a) = \\mathrm{{SHA256}}\\left(\\operatorname{{bytes}}_{{\\mathrm{{float64,le}}}}(a)\\right), \\qquad \\mathbb{{I}}_{{a,b}} = \\mathbb{{1}}\\left[H(a) = H(b)\\right].\\tag{11}$$

$$\\Delta(c_a, c_b) = \\left\\{ \\left(p,\\ c_a[p],\\ c_b[p]\\right) : c_a[p] \\neq c_b[p] \\right\\}.\\tag{12}$$

In Eq. (12), $p$ is the dotted key path; the repository functions `denoise_with_config`, `array_sha256`, and `diff_metadata` implement Eqs. (10)–(12), respectively.""",
    )
    slice_block("denoise_with_config")
    slice_block("array_sha256")
    slice_block("diff_metadata")

    md_pair(
        """### 2.6 合理性检查

在进入实验之前，对实现的基本保持性质做小规模确定性检查：移动平均保持常数序列；Savitzky–Golay 保持线性斜坡；小波软阈值保持零信号；Haar 正反变换可逆。""",
        """### 2.6 Sanity checks

Before the experiments, basic preservation properties are checked on tiny deterministic inputs: the moving average preserves a constant sequence; Savitzky–Golay preserves a linear ramp; wavelet soft thresholding preserves a zero signal; and the Haar transform round-trips.""",
    )
    code_pair(
        "teaching",
        """# 合理性检查：在极小的确定性输入上验证保持性质。
const = np.full(25, 3.25)
assert_close_sequence(moving_average(const, window=5), const, atol=1e-12, label="sanity.moving_average_const")
ramp = np.arange(101, dtype=float)
assert_close_sequence(savgol_denoise(ramp, window=11, polyorder=2), ramp, atol=1e-12, label="sanity.savgol_ramp")
zeros = np.zeros(64)
assert_close_sequence(wavelet_soft_threshold(zeros, level=3), zeros, atol=1e-12, label="sanity.wavelet_zero")
probe = np.sin(np.linspace(0.0, 6.0, 64))
approx, details = _haar_forward(probe, 3)
assert_close_sequence(_haar_inverse(approx, details), probe, atol=1e-12, label="sanity.haar_inverse")
print("[sanity] constant_preserved=True linear_preserved=True zero_preserved=True haar_roundtrip=True")""",
        """# Sanity checks: preservation properties on tiny deterministic inputs.
const = np.full(25, 3.25)
assert_close_sequence(moving_average(const, window=5), const, atol=1e-12, label="sanity.moving_average_const")
ramp = np.arange(101, dtype=float)
assert_close_sequence(savgol_denoise(ramp, window=11, polyorder=2), ramp, atol=1e-12, label="sanity.savgol_ramp")
zeros = np.zeros(64)
assert_close_sequence(wavelet_soft_threshold(zeros, level=3), zeros, atol=1e-12, label="sanity.wavelet_zero")
probe = np.sin(np.linspace(0.0, 6.0, 64))
approx, details = _haar_forward(probe, 3)
assert_close_sequence(_haar_inverse(approx, details), probe, atol=1e-12, label="sanity.haar_inverse")
print("[sanity] constant_preserved=True linear_preserved=True zero_preserved=True haar_roundtrip=True")""",
    )

    # ---------------- Section 3 ------------------------------------------
    md_pair(
        f"""## 3 实验设置

### 3.1 数据与来源

数据由 `toyrepo/toyreg/signals.py` 的 `generate_signal`（第 33–72 行）在固定种子 `{s['seed']}` 下确定性生成：时长 {s['duration_s']:.1f} s、采样率 {fs_hz:.0f} Hz、共 {s['n_samples']} 个采样点；干净分量包含 4 个低频基线正弦（频率 4、7、11、14 Hz）与 {s['n_events']} 个高斯包络猝发事件（类别 A 与 B 各 8 个，频率、幅值与包络宽度带固定种子抖动；事件中心时间小于 6.0 s 为训练时段，其余为测试时段），观测信号叠加标准差为 {s['noise_sigma']:.2f} 的高斯白噪声。全部数据为合成数据，无外部文件、权重或网络访问；证据层级为探索性合成证据。

嵌入数据为冻结数组（`noisy` 与 `clean`，`allow_pickle=False` 的纯数据 npz）：npz 文件 SHA-256 为 `{frozen['npz_sha256']}`，含噪数组 SHA-256 为 `{s['noisy_sha256']}`，干净数组 SHA-256 为 `{s['clean_sha256']}`。展开数据载荷单元可查看完整契约；运行单元会重新校验形状、有限性与哈希。

### 3.2 评测协议

评测分两种协议，数字不跨协议合并。协议 A（完整记录）：在全部 {s['n_samples']} 个采样点上按式 (2)–(3) 计算信噪比与信噪比提升，用于表 4.1 与表 5.2。协议 B（链式片段）：取 `[7.0, 9.0) s` 的 2000 个采样点，在片段内独立执行 Savitzky–Golay 去噪并按式 (2)–(3) 计算指标，用于表 4.2 与第 02、03 卷的链式重放；该协议的信噪比提升数值与协议 A 不同，属于片段噪声实现与边界处理的正常差异。

### 3.3 超参数与配置层级

**表 3.1.** 去噪相关参数的五层标注：函数默认参数、库默认执行路径、研究执行路径、受控变体（含需显式开启的实验特性）与诊断实验。各层在正文与表格中始终分开标注；库默认执行路径是一般用户的默认行为，研究执行路径是本册冻结结果与重放所使用的配置（不是库默认行为），受控变体与诊断实验仅用于消融或核查。

| 层级 | 方法 / 参数 | 说明 | 证据 |
|---|---|---|---|
| 函数默认参数 | `moving_average(x, window=5)`；`savgol_denoise(x, window=11, polyorder=2)`；`wavelet_soft_threshold(x, level=3, threshold_scale=0.5, experimental_cycle_spinning=False)` | 直接调用函数且不传覆盖参数时的行为 | `denoise.py:6, 27, 86-87` |
| 库默认执行路径（`LIBRARY_DEFAULT_CONFIG`） | 分发选择 `moving_average`，$W=5$；配置中另存有未在该路径调用的 Savitzky–Golay 11/2 与小波 3/0.5 | 一般用户的默认去噪行为 | `config.py:28-50`（`method` 第 30 行、`ma_window` 第 31 行） |
| 研究执行路径（`RESEARCH_CONFIG`） | 分发选择 `savgol`，$W=15$，$p=3$，`experimental_cycle_spinning=False`；配置中的 `ma_window=5`（第 55 行）与小波参数未被该路径调用 | 冻结结果与层级 T1/T2 使用的去噪前端 | `config.py:52-74` |
| 受控变体 | 显式调用 `moving_average` W=5；显式调用 `savgol_denoise` 并使用函数默认参数 11/2；显式切换到小波软阈值并采用研究参数 $L=3$、$c=0.5$（不是研究执行路径）；需显式开启的实验变体：小波软阈值 + 循环平移（$L=3$、$c=0.5$、8 次平移） | 仅用于第 4、5 节消融；实验变体不属于任何默认或历史层级配置 | `denoise.py:27, 86-87, 109`；`config.py:76-81` |
| 诊断实验 | 本册无阈值类诊断；4.2 节的“片段内独立去噪 vs 完整记录去噪切片”属于协议边界核查 | — | 第 4.2 节 |

### 3.4 环境、跨平台与 Colab 说明

- **依赖矩阵（构建与验证版本）**：Python 3.11.15；NumPy 2.2.6；SciPy 1.17.1；Matplotlib 3.11.2；nbformat 5.11.1；nbclient 0.11.0；ipykernel 7.4.0。最低要求为 Python ≥ 3.10、NumPy ≥ 1.26、SciPy ≥ 1.11、Matplotlib ≥ 3.8；无额外 pip 依赖。
- **macOS**：`python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`，运行时默认 CPU。
- **Windows**：`py -3.11 -m venv .venv`，激活后 `pip install numpy scipy matplotlib`（PyPI 默认提供 CPU 预编译安装包；无需 CUDA）。
- **Linux**：`python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`；若缺少中文字体，执行 `sudo apt-get install fonts-noto-cjk`（或安装 `fonts-wqy-microhei`）。
- **Colab**：首个代码单元为守卫单元，仅当检测到 `google.colab` 时安装 `fonts-noto-cjk` 并注册 Noto CJK 字体；本册无额外 Python 依赖。运行不访问网络或外部文件。
- **验证边界**：本册在 macOS（Python 3.11.15，CPU）上完整重建并重跑；Windows/Linux/Colab 由静态审计（`scripts/audit_notebook.py`，0 命中）、可移植写法与上述安装说明保障，未在对应设备上实测。CPU 默认路径使用固定种子与确定性数据，跨平台数值一致性限于浮点库版本相同的情形。""",
        f"""## 3 Experimental Setup

### 3.1 Data and provenance

Data are generated deterministically by `generate_signal` in `toyrepo/toyreg/signals.py` (lines 33–72) with fixed seed `{s['seed']}`: duration {s['duration_s']:.1f} s, sampling rate {fs_hz:.0f} Hz, {s['n_samples']} samples; the clean component contains four low-frequency baseline tones (4, 7, 11, and 14 Hz) and {s['n_events']} Gaussian-envelope burst events (eight of class A and eight of class B, with seeded jitter in carrier frequency, amplitude, and envelope width; event centre times below 6.0 s form the train span and the remainder the test span). The observation adds white Gaussian noise with standard deviation {s['noise_sigma']:.2f}. All data are synthetic; there are no external files, weights, or network access; the evidence tier is exploratory synthetic.

The embedded data are frozen arrays (`noisy` and `clean`, in a data-only npz with `allow_pickle=False`): the npz file SHA-256 is `{frozen['npz_sha256']}`, the noisy array SHA-256 is `{s['noisy_sha256']}`, and the clean array SHA-256 is `{s['clean_sha256']}`. Expand the data-payload cells to inspect the full contract; the runtime cell re-checks shapes, finiteness, and hashes.

### 3.2 Evaluation protocol

Evaluation uses two protocols whose numbers are never merged. Protocol A (full record) computes SNR and SNR improvement by Eqs. (2)–(3) over all {s['n_samples']} samples and populates Table 4.1 and Table 5.2. Protocol B (chain excerpt) takes the 2000 samples of `[7.0, 9.0) s`, runs Savitzky–Golay denoising independently inside the excerpt, and computes the same metrics for Table 4.2 and the chain replay of Volumes 02 and 03; its SNR improvement differs from Protocol A because the excerpt has its own noise realization and boundary handling.

### 3.3 Hyperparameters and configuration layers

**Table 3.1.** Five-layer labeling of denoising parameters: function defaults, the library default execution path, the research execution path, controlled variants (including the explicitly opt-in experimental feature), and diagnostic experiments. Every layer is labeled separately in prose and tables; the library default execution path is the ordinary user default, the research execution path is the configuration used by this volume's frozen results and replay (not a library default), and controlled variants and diagnostics are used solely for ablation or integrity checks.

| Layer | Method / parameters | Description | Evidence |
|---|---|---|---|
| Function default parameters | `moving_average(x, window=5)`; `savgol_denoise(x, window=11, polyorder=2)`; `wavelet_soft_threshold(x, level=3, threshold_scale=0.5, experimental_cycle_spinning=False)` | behaviour when each function is called directly without overrides | `denoise.py:6, 27, 86-87` |
| Library default execution path (`LIBRARY_DEFAULT_CONFIG`) | dispatch selects `moving_average`, $W=5$; the dictionary also stores Savitzky–Golay 11/2 and wavelet 3/0.5 values that this path does not call | ordinary user default denoising behaviour | `config.py:28-50` (`method` line 30, `ma_window` line 31) |
| Research execution path (`RESEARCH_CONFIG`) | dispatch selects `savgol`, $W=15$, $p=3$, `experimental_cycle_spinning=False`; `ma_window=5` (line 55) and the wavelet entries are not called by this path | frozen-result and tier T1/T2 denoising front-end | `config.py:52-74` |
| Controlled variants | explicit `moving_average` W=5; explicit `savgol_denoise` with its function-default parameters 11/2; explicit switch to wavelet soft thresholding with research parameters $L=3$, $c=0.5$ (not the research execution path); explicitly opt-in experimental variant: wavelet soft thresholding + cycle spinning ($L=3$, $c=0.5$, 8 shifts) | used only in the ablations of Sections 4–5; the experimental variant belongs to no default or historical tier configuration | `denoise.py:27, 86-87, 109`; `config.py:76-81` |
| Diagnostic experiments | none for thresholds in this volume; the window-local vs full-record slice comparison in Section 4.2 is a protocol-boundary check | — | Section 4.2 |

### 3.4 Environment, cross-platform, and Colab instructions

- **Dependency matrix (tested versions)**: Python 3.11.15; NumPy 2.2.6; SciPy 1.17.1; Matplotlib 3.11.2; nbformat 5.11.1; nbclient 0.11.0; ipykernel 7.4.0. Minimum requirements: Python ≥ 3.10, NumPy ≥ 1.26, SciPy ≥ 1.11, Matplotlib ≥ 3.8; no extra pip dependencies.
- **macOS**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; CPU is the default.
- **Windows**: `py -3.11 -m venv .venv`, activate, then `pip install numpy scipy matplotlib` (prebuilt CPU wheels come from PyPI by default; CUDA is not required).
- **Linux**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; if CJK fonts are missing, run `sudo apt-get install fonts-noto-cjk` (or install `fonts-wqy-microhei`).
- **Colab**: the first code cell is a guard that installs `fonts-noto-cjk` and registers the Noto CJK font only when `google.colab` is present; this volume needs no extra Python packages. Runs access no network or external files.
- **Verification boundaries**: this volume was fully rebuilt and re-run on macOS (Python 3.11.15, CPU); Windows/Linux/Colab are guaranteed by static audit (`scripts/audit_notebook.py`, 0 hits), portable patterns, and the install instructions above, not by on-device testing. The CPU default path uses fixed seeds and deterministic data; cross-platform numerical identity is limited to identical floating-point library versions.""",
    )

    # ---------------- Section 4 ------------------------------------------
    md_pair(
        f"""## 4 结果

### 4.1 完整记录信噪比比较

表 4.1 在完整 12 s 记录上按协议 A 给出各配置层的信噪比与信噪比提升，覆盖库默认执行路径、研究执行路径、受控变体与需显式开启的实验变体。数值越高越好；加粗标记各指标列的最优值（并列最优均加粗），包括实验变体行。

**表 4.1.** 完整记录去噪结果（{s['n_samples']} 个采样点，基准为干净参考信号；按协议 A 计算）。含噪输入行给出比较基准；各方法按配置层级标注。加粗为按指标方向（越高越好）的最优值，包括需显式开启的实验变体行。

| 方法（配置层级） | 参数 | 信噪比（dB） | 信噪比提升（dB） |
|---|---|---|---|
| 含噪输入（基准） | — | {f6(base_snr)} | 0.000000 |
| 移动平均（库默认执行路径） | W=5 | {f6(body['moving_average_default']['snr_denoised_db'])} | {f6(imp_ma)} |
| Savitzky–Golay（受控变体，函数默认参数） | W=11，p=2 | {f6(body['savgol_default']['snr_denoised_db'])} | {f6(imp_sg_def)} |
| Savitzky–Golay（研究执行路径） | W=15，p=3 | {f6(body['savgol_research']['snr_denoised_db'])} | {f6(imp_sg_res)} |
| 小波软阈值（受控变体：显式切换方法，研究参数） | L=3，c=0.5 | {f6(body['wavelet_soft_research']['snr_denoised_db'])} | {f6(imp_wav)} |
| 小波软阈值 + 循环平移（受控实验变体，需显式开启） | L=3，c=0.5，8 次平移 | **{f6(body['wavelet_soft_cycle_spinning_experimental']['snr_denoised_db'])}** | **{f6(imp_cs)}** |

**历史命名说明。** 冻结产物 `frozen_results.json`（由 `run_frozen.py` 生成）中的键名与标签沿用历史命名：`savgol_default` 行带有 `caliber` 值 `library_default`，但其实际语义是采用函数默认参数（W=11，p=2）的 Savitzky–Golay 受控变体；库默认执行路径仍是移动平均（W=5）。本册正文与表格按实际配置层语义标注。""",
        f"""## 4 Results

### 4.1 Full-record SNR comparison

Table 4.1 reports SNR and SNR improvement for each configuration layer on the full 12 s record under Protocol A, covering the library default execution path, the research execution path, controlled variants, and the explicitly opt-in experimental variant. Higher values are better; bold marks the best value per metric column (ties bolded), including the experimental row.

**Table 4.1.** Full-record denoising results ({s['n_samples']} samples, clean reference; Protocol A). The noisy input row is the comparison baseline; each method is labeled by configuration layer. Bold marks the best value per metric column (higher is better), including the explicitly opt-in experimental row.

| Method (configuration layer) | Parameters | SNR (dB) | SNR improvement (dB) |
|---|---|---|---|
| Noisy input (baseline) | — | {f6(base_snr)} | 0.000000 |
| Moving average (library default execution path) | W=5 | {f6(body['moving_average_default']['snr_denoised_db'])} | {f6(imp_ma)} |
| Savitzky–Golay (controlled variant, function default parameters) | W=11, p=2 | {f6(body['savgol_default']['snr_denoised_db'])} | {f6(imp_sg_def)} |
| Savitzky–Golay (research execution path) | W=15, p=3 | {f6(body['savgol_research']['snr_denoised_db'])} | {f6(imp_sg_res)} |
| Wavelet soft threshold (controlled variant: explicit method switch, research parameters) | L=3, c=0.5 | {f6(body['wavelet_soft_research']['snr_denoised_db'])} | {f6(imp_wav)} |
| Wavelet soft threshold + cycle spinning (controlled experimental variant, opt-in) | L=3, c=0.5, 8 shifts | **{f6(body['wavelet_soft_cycle_spinning_experimental']['snr_denoised_db'])}** | **{f6(imp_cs)}** |

**Historical naming note.** Legacy key names and labels in the frozen artifact `frozen_results.json` (generated by `run_frozen.py`) are retained for hash stability: the `savgol_default` row carries `caliber` value `library_default`, but its semantic configuration layer is the controlled variant calling Savitzky–Golay with its function-default parameters (W=11, p=2); the library default execution path remains `moving_average` (W=5). Prose and tables in this volume use the semantic configuration-layer labels.""",
    )
    code_pair(
        "teaching",
        """# 由嵌入数据重算表 4.1，并断言与冻结结果一致。
eval_configs = {
    "moving_average_default": {"method": "moving_average", "ma_window": 5},
    "savgol_default": {"method": "savgol", "savgol_window": 11, "savgol_polyorder": 2},
    "savgol_research": PAYLOAD["calibers"]["research"]["denoise"],
    "wavelet_soft_research": {"method": "wavelet", "wavelet_level": 3, "wavelet_scale": 0.5, "experimental_cycle_spinning": False},
    "wavelet_soft_cycle_spinning_experimental": PAYLOAD["calibers"]["experimental_ablation"]["denoise"],
}
base_snr = snr_db(NOISY, CLEAN)
assert abs(base_snr - EXPECTED["base_snr_db"]) < 1e-9
for key, cfg in eval_configs.items():
    den = denoise_with_config(NOISY, cfg)
    snr_den = snr_db(den, CLEAN)
    snr_imp = snr_improvement_db(den, NOISY, CLEAN)
    exp = EXPECTED["denoise_full"][key]
    assert abs(snr_den - exp["snr_denoised_db"]) < 1e-9
    assert abs(snr_imp - exp["snr_improvement_db"]) < 1e-9
    assert den.shape == NOISY.shape and np.all(np.isfinite(den))
    print(f"[full] method={key} snr_denoised_db={snr_den:.6f} snr_improvement_db={snr_imp:.6f}")
print(f"[frozen_check] table_4_1_matches_frozen=True base_snr_db={base_snr:.6f}")""",
        """# Recompute Table 4.1 from embedded data and assert agreement with frozen results.
eval_configs = {
    "moving_average_default": {"method": "moving_average", "ma_window": 5},
    "savgol_default": {"method": "savgol", "savgol_window": 11, "savgol_polyorder": 2},
    "savgol_research": PAYLOAD["calibers"]["research"]["denoise"],
    "wavelet_soft_research": {"method": "wavelet", "wavelet_level": 3, "wavelet_scale": 0.5, "experimental_cycle_spinning": False},
    "wavelet_soft_cycle_spinning_experimental": PAYLOAD["calibers"]["experimental_ablation"]["denoise"],
}
base_snr = snr_db(NOISY, CLEAN)
assert abs(base_snr - EXPECTED["base_snr_db"]) < 1e-9
for key, cfg in eval_configs.items():
    den = denoise_with_config(NOISY, cfg)
    snr_den = snr_db(den, CLEAN)
    snr_imp = snr_improvement_db(den, NOISY, CLEAN)
    exp = EXPECTED["denoise_full"][key]
    assert abs(snr_den - exp["snr_denoised_db"]) < 1e-9
    assert abs(snr_imp - exp["snr_improvement_db"]) < 1e-9
    assert den.shape == NOISY.shape and np.all(np.isfinite(den))
    print(f"[full] method={key} snr_denoised_db={snr_den:.6f} snr_improvement_db={snr_imp:.6f}")
print(f"[frozen_check] table_4_1_matches_frozen=True base_snr_db={base_snr:.6f}")""",
    )
    md_pair(
        f"""表 4.1 显示三项与配置层级有关的差异。其一，库默认执行路径的移动平均（W=5，提升 {f6(imp_ma)} dB）高于以函数默认参数显式调用的 Savitzky–Golay 受控变体（W=11，p=2，提升 {f6(imp_sg_def)} dB），说明函数默认参数下的 Savitzky–Golay 优势尚未体现。其二，研究执行路径的 Savitzky–Golay（W=15，p=3）提升 {f6(imp_sg_res)} dB，比函数默认参数受控变体高 {f6(imp_sg_res - imp_sg_def)} dB；采用研究参数的显式小波受控变体为 {f6(imp_wav)} dB，低于研究执行路径 Savitzky–Golay {f6(imp_sg_res - imp_wav)} dB。其三，需显式开启的循环平移实验变体达到 {f6(imp_cs)} dB（表内最高值，已加粗），比研究执行路径 Savitzky–Golay 再高 {f6(imp_cs - imp_sg_res)} dB，但它不属于任何默认或研究执行路径，只作为实验报告。需要强调，本节指标衡量相对干净参考的波形保真度，并不单独证明下游事件检测更优；检测与分类分别在第 02、03 卷评估。""",
        f"""Table 4.1 shows three configuration-layer differences. First, the library default execution path's moving average (W=5, {f6(imp_ma)} dB) is higher than the controlled variant calling Savitzky–Golay with its function-default parameters (W=11, p=2, {f6(imp_sg_def)} dB), so the latter's advantage does not appear under function-default parameters. Second, the research execution path's Savitzky–Golay (W=15, p=3) reaches {f6(imp_sg_res)} dB, {f6(imp_sg_res - imp_sg_def)} dB above the function-default controlled variant; the explicit wavelet controlled variant with research parameters reaches {f6(imp_wav)} dB, {f6(imp_sg_res - imp_wav)} dB below research-execution Savitzky–Golay. Third, the explicitly opt-in cycle-spinning experimental variant reaches {f6(imp_cs)} dB (the highest value in the table, bolded), a further {f6(imp_cs - imp_sg_res)} dB above research-execution Savitzky–Golay, but it belongs to neither the library default nor the research execution path and is reported only as an experiment. Note that this metric measures waveform fidelity to the clean reference and does not by itself establish better downstream event detection; detection and classification are evaluated in Volumes 02 and 03.""",
    )

    fig41_en = f"""# Figure 4.1: full-record context and chain-excerpt time-domain comparison (window-local denoising).
events = EXPECTED["events"]
cw = EXPECTED["chain_window"]
raw_w_plot = NOISY[cw["i0"]:cw["i1"]]
clean_w_plot = CLEAN[cw["i0"]:cw["i1"]]
den_w_plot = denoise_with_config(raw_w_plot, PAYLOAD["calibers"]["research"]["denoise"])
assert abs(snr_improvement_db(den_w_plot, raw_w_plot, clean_w_plot) - EXPECTED["chain_denoise"]["snr_improvement_db"]) < 1e-9
t_full = np.arange(NOISY.shape[0]) / S["fs_hz"]
y_lim = float(np.max(np.abs(NOISY))) * 1.06
fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.4))
ax = axes[0]
# Overview panel draws every second sample for file size; metrics use all samples.
ax.plot(t_full[::2], NOISY[::2], color=SEMANTIC_COLORS["noisy"], linewidth=0.6, linestyle=":", label=LABELS["legend_noisy"])
truth_times = [e["time_s"] for e in events]
ax.plot(truth_times, np.full(len(truth_times), 0.92 * y_lim), linestyle="none", marker="v", markersize=6, color=SEMANTIC_COLORS["truth"], label=LABELS["legend_truth_ticks"])
ax.axvline(S["train_end_s"], color=SEMANTIC_COLORS["truth"], linestyle="--", linewidth=1.0)
ax.text(S["train_end_s"] + 0.15, 0.75 * y_lim, LABELS["split_label"], fontsize=8)
ax.set_title(LABELS["fig41_panel_a_title"], loc="left")
ax.set_xlabel(LABELS["xlabel_time"])
ax.set_ylabel(LABELS["ylabel_amplitude"])
ax.set_xlim(0.0, S["duration_s"])
ax.set_ylim(-y_lim, y_lim)
finish_ax(ax, grid_axis="both")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, frameon=False, fontsize=8)
ax = axes[1]
t_w = cw["start_s"] + np.arange(raw_w_plot.shape[0]) / S["fs_hz"]
ax.plot(t_w, raw_w_plot, color=SEMANTIC_COLORS["noisy"], linewidth=0.9, linestyle=":", label=LABELS["legend_noisy"])
ax.plot(t_w, clean_w_plot, color=SEMANTIC_COLORS["clean"], linewidth=1.0, linestyle="-", label=LABELS["legend_clean"])
ax.plot(t_w, den_w_plot, color=SEMANTIC_COLORS["savgol"], linewidth=1.6, linestyle="-", label=LABELS["legend_savgol"])
for e in events:
    if cw["start_s"] <= e["time_s"] < cw["end_s"]:
        ax.axvline(e["time_s"], color=SEMANTIC_COLORS["truth"], linestyle="--", linewidth=0.9)
        ax.text(e["time_s"] + 0.03, 0.75 * y_lim, f"{{LABELS['event_word']}} {{e['cls']}} ({{e['time_s']:.2f}} s)", fontsize=8)
ax.set_xlabel(LABELS["xlabel_time"])
ax.set_ylabel(LABELS["ylabel_amplitude"])
ax.set_xlim(cw["start_s"], cw["end_s"])
ax.set_ylim(-y_lim, y_lim)
finish_ax(ax, grid_axis="both")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=8)
assert_no_glyph_warnings(fig)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for _ax in axes:
    _leg_bb = _ax.get_legend().get_window_extent(renderer)
    _ax_bb = _ax.get_window_extent(renderer)
    assert _leg_bb.y0 >= _ax_bb.y1, (_leg_bb.y0, _ax_bb.y1)
assert axes[0].get_title(loc="left") == LABELS["fig41_panel_a_title"]
assert not axes[0].get_legend().get_window_extent(renderer).overlaps(axes[0]._left_title.get_window_extent(renderer)), "legend overlaps left title"
print("[fig_boundary] fig4_1_legends_outside_axes=True title_overlap=False")
show_fig(fig)"""
    fig41_zh = fig41_en.replace(
        "# Figure 4.1: full-record context and chain-excerpt time-domain comparison (window-local denoising).",
        "# 图 4.1：完整记录背景与链式片段时域对比（窗口内独立去噪）。")
    md_pair(
        """### 4.2 链式片段与时域行为

图 4.1 将完整记录背景与 [7.0, 9.0) s 链式片段放在同一视图中：上图为完整 12 s 含噪信号、真实事件位置（顶部倒三角）与训练/测试划分；下图为片段内干净参考、含噪信号与窗口内独立执行的研究执行路径 Savitzky–Golay 去噪结果（与表 4.2 及 `CHAIN 01` 处理顺序一致），竖虚线标出两个真实事件（类别 B 与 A）。在片段内，去噪曲线抑制了高频噪声波动，同时保持了猝发事件的包络形态。""",
        """### 4.2 Chain excerpt and time-domain behaviour

Figure 4.1 places the full-record context and the [7.0, 9.0) s chain excerpt in one view: the upper panel shows the full 12 s noisy signal, true event locations (top triangles), and the train/test split; the lower panel shows the clean reference, noisy signal, and window-local research-execution Savitzky–Golay output inside the excerpt (matching Table 4.2 and `CHAIN 01` processing order), with dashed vertical lines at the two true events (classes B and A). Inside the excerpt, the denoised curve suppresses high-frequency noise fluctuations while preserving the burst envelope shape.""",
    )
    code_pair("teaching", fig41_zh, fig41_en)
    md_pair(
        f"""**图 4.1.** 完整记录背景（上）与链式片段 [7.0, 9.0) s 局部放大（下）。灰色点线为含噪信号，黑色实线为干净参考，蓝色实线为窗口内独立执行的研究执行路径 Savitzky–Golay 输出（与表 4.2 及 `CHAIN 01` 处理顺序一致）；黑色虚线与文字标注真实事件，顶部倒三角标出全部真实事件位置。若改用完整记录去噪输出在片段上的切片，则仅有 {n_boundary_diff} 个边界样本不同（最大绝对差 {boundary_max:.6f}），该切片对应的片段信噪比提升为 {full_slice_imp:.6f} dB，而窗口内独立去噪为 {f6(chain_exp['snr_improvement_db'])} dB。读法：片段内去噪输出紧跟干净参考并保留两处猝发。""",
        f"""**Figure 4.1.** Full-record context (top) and zoom on the [7.0, 9.0) s chain excerpt (bottom). Gray dotted line: noisy signal; black solid line: clean reference; blue solid line: window-local research-execution Savitzky–Golay output (matching Table 4.2 and `CHAIN 01` processing order); black dashed lines and text mark true events, and top triangles mark all true event locations. Slicing the full-record denoised output instead would differ only at {n_boundary_diff} boundary samples (maximum absolute difference {boundary_max:.6f}) and give an excerpt SNR improvement of {full_slice_imp:.6f} dB versus {f6(chain_exp['snr_improvement_db'])} dB for window-local denoising. Reading: the denoised output follows the clean reference and retains both bursts in the excerpt.""",
    )
    fig42_en = """# Figure 4.2: SNR improvement by denoising configuration (value labels + hatching).
order = [
    "moving_average_default",
    "savgol_default",
    "savgol_research",
    "wavelet_soft_research",
    "wavelet_soft_cycle_spinning_experimental",
]
hatches = ["/", "\\\\", "", "xx", ".."]
colors = [
    SEMANTIC_COLORS["moving_average"],
    SEMANTIC_COLORS["savgol"],
    SEMANTIC_COLORS["savgol"],
    SEMANTIC_COLORS["wavelet"],
    SEMANTIC_COLORS["wavelet_cs"],
]
values = [EXPECTED["denoise_full"][key]["snr_improvement_db"] for key in order]
fig, ax = plt.subplots(figsize=(9.0, 4.6))
bars = ax.bar(np.arange(len(order)), values, color=colors, edgecolor="#333333", linewidth=0.8, width=0.62)
assert len(bars) == len(hatches) == 5
for bar, hatch in zip(bars, hatches, strict=True):
    bar.set_hatch(hatch)
for idx, value in enumerate(values):
    ax.text(idx, value + 0.14, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(np.arange(len(order)))
ax.set_xticklabels(LABELS["fig42_methods"], fontsize=8)
ax.set_ylabel(LABELS["fig42_ylabel"])
ax.set_xlabel(LABELS["fig42_xlabel"])
ax.set_ylim(0.0, max(values) * 1.18)
finish_ax(ax, grid_axis="y")
assert_no_glyph_warnings(fig)
show_fig(fig)"""
    fig42_zh = fig42_en.replace(
        "# Figure 4.2: SNR improvement by denoising configuration (value labels + hatching).",
        "# 图 4.2：不同去噪配置的信噪比提升（数值标注 + 阴影线冗余编码）。")
    md_pair(
        """图 4.2 以柱状图汇总五种配置的信噪比提升，柱顶直接标注数值并用不同阴影线区分配置，避免仅依赖颜色传达类别。研究执行路径 Savitzky–Golay 明显高于库默认执行路径的移动平均与采用函数默认参数的 Savitzky–Golay 受控变体；受控实验变体（循环平移）柱最高，标签中明确标注其需显式开启。""",
        """Figure 4.2 summarizes SNR improvement for the five configurations as bars with direct value labels and distinct hatches, so categories are not conveyed by color alone. Research-execution Savitzky–Golay clearly exceeds the library-default moving average and the function-default Savitzky–Golay controlled variant; the controlled experimental cycle-spinning bar is tallest and is explicitly labelled as opt-in.""",
    )
    code_pair("teaching", fig42_zh, fig42_en)
    md_pair(
        """**图 4.2.** 完整记录上的信噪比提升（dB，越高越好）。柱色与阴影线：移动平均（橙色，斜线）、Savitzky–Golay 受控变体与研究执行路径（蓝色，分别为反斜线与纯色）、小波软阈值受控变体（绿色，交叉线）、小波软阈值 + 循环平移受控实验变体（紫红色，点线）。读法：同一方法在函数默认参数与研究执行路径之间存在明显差距，实验变体的增益需在显式开启前提下解读。""",
        """**Figure 4.2.** SNR improvement on the full record (dB, higher is better). Bar colors and hatches: moving average (orange, slashes), Savitzky–Golay controlled variant and research execution path (blue, backslashes and solid), wavelet soft-threshold controlled variant (green, cross-hatch), and wavelet soft threshold + cycle spinning controlled experimental variant (mauve, dots). Reading: function-default parameters and the research execution path differ markedly for the same method, and the experimental gain must be read under the explicit opt-in condition.""",
    )
    md_pair(
        f"""表 4.2 给出协议 B（链式片段 [7.0, 9.0) s，窗口内独立去噪）的数值，与表 4.1 的完整记录协议分开报告。片段含噪信噪比为 {f6(chain_exp['snr_noisy_db'])} dB，局部 Savitzky–Golay 去噪后为 {f6(chain_exp['snr_denoised_db'])} dB，提升 {f6(chain_exp['snr_improvement_db'])} dB。

**表 4.2.** 链式片段去噪结果（[7.0, 9.0) s，2000 个采样点，按协议 B 在片段内独立执行研究执行路径 Savitzky–Golay 去噪）。数值与表 4.1 的完整记录协议不同，不得混用。

| 项目 | 数值（dB） |
|---|---|
| 含噪片段信噪比 | {f6(chain_exp['snr_noisy_db'])} |
| 去噪片段信噪比 | {f6(chain_exp['snr_denoised_db'])} |
| 信噪比提升（片段协议） | {f6(chain_exp['snr_improvement_db'])} |""",
        f"""Table 4.2 reports Protocol B (chain excerpt [7.0, 9.0) s, window-local denoising) separately from the full-record Protocol A of Table 4.1. The excerpt's noisy SNR is {f6(chain_exp['snr_noisy_db'])} dB, rising to {f6(chain_exp['snr_denoised_db'])} dB after local Savitzky–Golay denoising, an improvement of {f6(chain_exp['snr_improvement_db'])} dB.

**Table 4.2.** Chain-excerpt denoising results ([7.0, 9.0) s, 2000 samples, independent research-execution Savitzky–Golay denoising inside the excerpt under Protocol B). These values differ from the full-record Protocol A of Table 4.1 and must not be mixed.

| Quantity | Value (dB) |
|---|---|
| Noisy excerpt SNR | {f6(chain_exp['snr_noisy_db'])} |
| Denoised excerpt SNR | {f6(chain_exp['snr_denoised_db'])} |
| SNR improvement (excerpt protocol) | {f6(chain_exp['snr_improvement_db'])} |""",
    )
    chain_code = """\
# Chain-excerpt replay: window-local Savitzky-Golay denoising and standardized CHAIN line.
cw = EXPECTED["chain_window"]
assert isinstance(cw["i0"], int) and isinstance(cw["i1"], int)
assert float(cw["start_s"]) == 7.0 and float(cw["end_s"]) == 9.0
assert cw["i0"] == 7000 and cw["i1"] == 9000 and cw["n_samples"] == 2000
assert cw["n_samples"] == cw["i1"] - cw["i0"]
assert cw["i0"] == int(round(float(cw["start_s"]) * FS_HZ))
assert cw["i1"] == int(round(float(cw["end_s"]) * FS_HZ))
assert (float(cw["end_s"]) - float(cw["start_s"])) * FS_HZ == float(cw["n_samples"])
i0, i1 = cw["i0"], cw["i1"]
raw_w = NOISY[i0:i1]
clean_w = CLEAN[i0:i1]
assert array_sha256(raw_w) == cw["raw_sha256"]
assert array_sha256(clean_w) == cw["clean_sha256"]
den_w = denoise_with_config(raw_w, PAYLOAD["calibers"]["research"]["denoise"])
snr_before = snr_db(raw_w, clean_w)
snr_after = snr_db(den_w, clean_w)
snr_imp = snr_improvement_db(den_w, raw_w, clean_w)
exp_chain = EXPECTED["chain_denoise"]
assert abs(snr_before - exp_chain["snr_noisy_db"]) < 1e-9
assert abs(snr_after - exp_chain["snr_denoised_db"]) < 1e-9
assert abs(snr_imp - exp_chain["snr_improvement_db"]) < 1e-9
assert den_w.shape == (cw["n_samples"],) and np.all(np.isfinite(den_w))
den_full_ref = denoise_with_config(NOISY, PAYLOAD["calibers"]["research"]["denoise"])
diff_w = np.abs(den_w - den_full_ref[i0:i1])
n_boundary = int(np.sum(diff_w > 1e-12))
boundary_max_diff = float(diff_w.max())
assert n_boundary == 14 and abs(boundary_max_diff - 0.285224) < 1e-6
edge_margin = 7
assert_same_shape(den_w[edge_margin:cw["n_samples"] - edge_margin], den_full_ref[i0 + edge_margin:i1 - edge_margin], "chain.interior")
assert_equal_sequence(den_w[edge_margin:cw["n_samples"] - edge_margin], den_full_ref[i0 + edge_margin:i1 - edge_margin], "chain.interior")
full_slice_imp = snr_improvement_db(den_full_ref[i0:i1], raw_w, clean_w)
assert abs(full_slice_imp - 7.988310) < 1e-6
print(f"[frozen_check] chain_denoise_matches_frozen=True interior_exact=True boundary_samples={n_boundary} boundary_max_abs_diff={boundary_max_diff:.6f} full_record_slice_snr_improvement_db={full_slice_imp:.6f}")
print(f"CHAIN 01 denoise: window=[{cw['start_s']:.1f},{cw['end_s']:.1f})s n_samples={cw['n_samples']} method=savgol(15,3) snr_noisy_db={snr_before:.6f} snr_denoised_db={snr_after:.6f} snr_improvement_db={snr_imp:.6f}")"""
    md_pair(
        """下列代码在片段 `[7.0, 9.0)`（采样点 7000:9000）上重新执行去噪，断言数值与冻结结果一致，并验证片段内部（去除两端各 7 个采样点、共 14 个边界样本）去噪输出与完整记录切片逐元素相等；边界样本因 Savitzky–Golay 在记录两端采用 `mode="interp"` 边界拟合而不同，两个真实事件均位于片段内部，不受影响。最后一行输出半开窗口记法的标准化 `CHAIN 01` 摘要，供第 00 卷链式重放与一致性检查脚本解析。""",
        """The cell below re-executes denoising on the `[7.0, 9.0)` excerpt (samples 7000:9000), asserts agreement with frozen results, and verifies that the interior of the window-local denoised output (excluding a 7-sample margin at each end, i.e. 14 boundary samples in total) is bitwise equal to the slice of the full-record denoised output; the boundary samples differ because Savitzky–Golay applies `mode="interp"` edge fitting at record ends, and both true events lie in the interior and are unaffected. Its final line prints the standardized `CHAIN 01` summary (half-open window notation) parsed by the Volume 00 chain replay and the consistency checker.""",
    )
    code_shared("teaching", chain_code)
    md_pair(
        f"""片段协议的信噪比提升为 {f6(chain_exp['snr_improvement_db'])} dB，低于完整记录协议研究执行路径的 {f6(imp_sg_res)} dB；差异来自片段自身的噪声实现、样本长度与边界条件，而非去噪器变化。两套协议均以研究执行路径的 Savitzky–Golay 为对象，读者不应把 {f6(chain_exp['snr_improvement_db'])} dB 当作完整记录的复现值；若改用完整记录去噪结果在片段上的切片，则得到 {full_slice_imp:.6f} dB，与窗口内独立去噪只差边界样本（见 4.2 节图 4.1 题注与 6 节讨论）。""",
        f"""The excerpt protocol yields an SNR improvement of {f6(chain_exp['snr_improvement_db'])} dB, below the {f6(imp_sg_res)} dB of the research execution path on the full record; the difference reflects the excerpt's noise realization, sample length, and boundary conditions rather than a different denoiser. Both protocols target research-execution Savitzky–Golay, and the {f6(chain_exp['snr_improvement_db'])} dB value must not be read as a full-record reproduction; slicing the full-record denoised output instead gives {full_slice_imp:.6f} dB, differing only at boundary samples (see the Figure 4.1 caption and Section 6).""",
    )

    # ---------------- Section 5 ------------------------------------------
    t0_imp = 0.0
    table51_zh = f"""## 5 消融与历史演进

### 5.1 历史层级与前端哈希

层级元数据定义在 `toyrepo/toyreg/config.py`（`TIER_METADATA`，第 83–122 行），由 `diff_metadata` 比较叶节点差异得到表 5.1，而非凭记忆填写。T0 不对信号去噪；T1 与 T2 采用相同的研究执行路径 Savitzky–Golay 前端（W=15，p=3），仅检测阶段不同。对两个层级的去噪输出在同一运行内计算 SHA-256 可验证：T1 与 T2 的前端输出哈希完全相同，而 T0 不同；表内哈希前缀来自冻结快照，仅作溯源标识。

**表 5.1.** 与去噪模块相关的历史层级特征矩阵（T0–T2）。去噪相关列取自层级元数据与冻结结果；信噪比提升列按越高越好加粗最优值（T1 与 T2 并列最优均加粗）；哈希前缀为冻结快照溯源值，同一运行内 T1/T2 哈希相等由运行单元断言；T2 的检测差异见第 02 卷。

| 层级 | 去噪方法 | 窗长/阶数 | 信噪比提升（dB） | 冻结快照去噪哈希（前缀） | 说明 |
|---|---|---|---|---|---|
| T0 | `none` | — | {f6(t0_imp)} | `{frontend['T0'][:16]}` | 原始信号，未去噪 |
| T1 | `savgol` | 15 / 3 | **{f6(imp_sg_res)}** | `{frontend['T1'][:16]}` | 研究执行路径前端，固定阈值检测 |
| T2 | `savgol` | 15 / 3 | **{f6(imp_sg_res)}** | `{frontend['T2'][:16]}` | 与 T1 共享去噪前端，自适应阈值检测 |"""
    table51_en = f"""## 5 Ablation and Historical Evolution

### 5.1 Historical tiers and front-end hash

Tier metadata are defined in `toyrepo/toyreg/config.py` (`TIER_METADATA`, lines 83–122), and Table 5.1 is produced by diffing metadata leaves with `diff_metadata` rather than from recall. T0 leaves the signal undenoised; T1 and T2 share the same research-execution Savitzky–Golay front-end (W=15, p=3) and differ only in detection. Computing SHA-256 over the denoised outputs within the same run verifies that T1 and T2 have identical front-end hashes while T0 differs; hash prefixes in the table are frozen-snapshot provenance identifiers.

**Table 5.1.** Denoising-relevant historical-tier feature matrix (T0–T2). Denoising columns come from tier metadata and frozen results; SNR improvement is bolded for the best value (higher is better; T1 and T2 tie and are both bolded); hash prefixes are frozen-snapshot provenance values, while same-run T1/T2 hash equality is asserted by the runtime cell; the T2 detection difference is covered in Volume 02.

| Tier | Denoise method | Window / order | SNR improvement (dB) | Frozen-snapshot denoised hash (prefix) | Note |
|---|---|---|---|---|---|
| T0 | `none` | — | {f6(t0_imp)} | `{frontend['T0'][:16]}` | raw signal, no denoising |
| T1 | `savgol` | 15 / 3 | **{f6(imp_sg_res)}** | `{frontend['T1'][:16]}` | research-execution front-end, fixed-threshold detection |
| T2 | `savgol` | 15 / 3 | **{f6(imp_sg_res)}** | `{frontend['T2'][:16]}` | shares T1 front-end, adaptive-threshold detection |"""
    md_pair(table51_zh, table51_en)
    meta_cell = """\
# Metadata diff and same-run front-end hash comparison for tiers T0-T2.
tier_meta = EXPECTED["tier_metadata"]
diff01 = diff_metadata(tier_meta["T0"], tier_meta["T1"])
diff12 = diff_metadata(tier_meta["T1"], tier_meta["T2"])
assert diff01 == EXPECTED["metadata_diff"]["T0_to_T1"]
assert diff12 == EXPECTED["metadata_diff"]["T1_to_T2"]
for change in diff01:
    print(f"[diff] T0->T1 path={change['path']} from={change['from']} to={change['to']}")
for change in diff12:
    print(f"[diff] T1->T2 path={change['path']} from={change['from']} to={change['to']}")
hash_expected = EXPECTED["frontend_hash"]
assert hash_expected["T1_equals_T2"] is True and hash_expected["T0"] != hash_expected["T1"]
den_t0 = denoise_with_config(NOISY, tier_meta["T0"]["denoise"])
den_t1 = denoise_with_config(NOISY, tier_meta["T1"]["denoise"])
den_t2 = denoise_with_config(NOISY, tier_meta["T2"]["denoise"])
assert_same_shape(den_t1, den_t2, "tiers.T1_T2")
assert_equal_sequence(den_t1, den_t2, "tiers.T1_T2")
same_run_h0 = array_sha256(den_t0)
same_run_h1 = array_sha256(den_t1)
same_run_h2 = array_sha256(den_t2)
assert same_run_h1 == same_run_h2 and same_run_h0 != same_run_h1
print(f"[hash] same_run T1={same_run_h1} T2={same_run_h2} equal=True T0_differs=True frozen_snapshot_T1_prefix={hash_expected['T1'][:16]}")
print("[frozen_check] metadata_diff_matches_frozen=True frontend_equality_flag=True")"""
    code_shared("teaching", meta_cell)
    md_pair(
        """元数据差异输出显示：T0→T1 改变去噪方法（`none`→`savgol`）并新增窗长 15 与阶数 3；T1→T2 只改变检测字段，去噪字段无差异。同一运行内重算的哈希与元数据结论一致：T1 与 T2 的去噪输出哈希相等，说明第 02 卷的 T1→T2 对比隔离了阈值策略，而去噪模块在 T2 中没有被改动。""",
        """The metadata diff output shows that T0→T1 changes the denoise method (`none`→`savgol`) and adds window 15 and order 3, whereas T1→T2 changes only detection fields and no denoise field. Same-run hashes agree with the metadata: the T1 and T2 denoised hashes are equal, so the T1→T2 comparison in Volume 02 isolates the threshold strategy and the denoising module is untouched at T2.""",
    )
    ref_imp = verified_full["savgol_research"]["snr_improvement_db"]
    assert abs(ref_imp - imp_sg_res) < 1e-12
    canonical_table52_labels = {
        "zh": {
            "moving_average_default": "移动平均（库默认执行路径）",
            "savgol_default": "Savitzky–Golay（受控变体，函数默认参数）",
            "savgol_research": "Savitzky–Golay（研究执行路径）",
            "wavelet_soft_research": "小波软阈值（受控变体：显式切换方法，研究参数）",
            "wavelet_soft_cycle_spinning_experimental": "小波软阈值 + 循环平移（受控实验变体，需显式开启）",
        },
        "en": {
            "moving_average_default": "Moving average (library default execution path)",
            "savgol_default": "Savitzky–Golay (controlled variant, function default parameters)",
            "savgol_research": "Savitzky–Golay (research execution path)",
            "wavelet_soft_research": "Wavelet soft threshold (controlled variant: explicit method switch, research parameters)",
            "wavelet_soft_cycle_spinning_experimental": "Wavelet soft threshold + cycle spinning (controlled experimental variant, opt-in)",
        },
    }
    expected_labels52_snapshot = copy.deepcopy(canonical_table52_labels)
    table52_labels = {
        "zh": [
            "移动平均（库默认执行路径）",
            "Savitzky–Golay（受控变体，函数默认参数）",
            "Savitzky–Golay（研究执行路径）",
            "小波软阈值（受控变体：显式切换方法，研究参数）",
            "小波软阈值 + 循环平移（受控实验变体，需显式开启）",
        ],
        "en": [
            "Moving average (library default execution path)",
            "Savitzky–Golay (controlled variant, function default parameters)",
            "Savitzky–Golay (research execution path)",
            "Wavelet soft threshold (controlled variant: explicit method switch, research parameters)",
            "Wavelet soft threshold + cycle spinning (controlled experimental variant, opt-in)",
        ],
    }
    rows_zh = [
        (table52_labels["zh"][0], "W=5", imp_ma),
        (table52_labels["zh"][1], "W=11，p=2", imp_sg_def),
        (table52_labels["zh"][2], "W=15，p=3", imp_sg_res),
        (table52_labels["zh"][3], "L=3，c=0.5", imp_wav),
        (table52_labels["zh"][4], "L=3，c=0.5，8 次平移", imp_cs),
    ]
    rows_en = [
        (table52_labels["en"][0], "W=5", imp_ma),
        (table52_labels["en"][1], "W=11, p=2", imp_sg_def),
        (table52_labels["en"][2], "W=15, p=3", imp_sg_res),
        (table52_labels["en"][3], "L=3, c=0.5", imp_wav),
        (table52_labels["en"][4], "L=3, c=0.5, 8 shifts", imp_cs),
    ]
    keys_order = ["moving_average_default", "savgol_default", "savgol_research",
                  "wavelet_soft_research", "wavelet_soft_cycle_spinning_experimental"]
    assert len(keys_order) == len(rows_zh) == len(rows_en) == 5, "table 5.2 must have five variants"
    assert len(set(keys_order)) == 5
    for _locale in ("zh", "en"):
        _canonical_order = [
            expected_labels52_snapshot[_locale][key] for key in keys_order
        ]
        assert len(set(_canonical_order)) == 5
        assert table52_labels[_locale] == _canonical_order, (
            f"table 5.2 {_locale} render label catalog differs from "
            f"method-key label catalog")
    assert [r[0] for r in rows_zh] == [
        expected_labels52_snapshot["zh"][key] for key in keys_order
    ], "table 5.2 zh render label/key order"
    assert [r[0] for r in rows_en] == [
        expected_labels52_snapshot["en"][key] for key in keys_order
    ], "table 5.2 en render label/key order"

    header_en = ("**Table 5.2.** Controlled denoising variants (full record, Protocol A). "
                 "The last row is an explicitly opt-in experimental variant and belongs to no "
                 "default or research execution path and no historical tier definition. Bold marks "
                 "the best value per metric column (higher is better); hash prefixes are frozen-snapshot "
                 "provenance values.\n\n"
                 "| Layer / variant | Parameters | SNR improvement (dB) | Relative to research-execution Savitzky–Golay (dB) | Frozen-snapshot denoised hash (prefix) |\n"
                 "|---|---|---|---|---|\n")
    best_imp_52 = max(v for _, _, v in rows_zh)
    best_rel_52 = max(v - ref_imp for _, _, v in rows_zh)
    def _row52(label, params, value, key, best_imp, best_rel):
        imp_txt = f"**{f6(value)}**" if abs(value - best_imp) < 1e-12 else f6(value)
        rel_txt = f"**{value - ref_imp:+.6f}**" if abs((value - ref_imp) - best_rel) < 1e-12 else f"{value - ref_imp:+.6f}"
        return f"| {label} | {params} | {imp_txt} | {rel_txt} | `{body[key]['denoised_sha256'][:16]}` |\n"
    table52_zh = "**表 5.2.** 受控去噪变体（完整记录，协议 A）。最后一行为需显式开启的受控实验变体，不参与任何默认或研究执行路径及历史层级定义。加粗为按指标方向（越高越好）的最优值；哈希前缀为冻结快照溯源值。\n\n| 配置层级 / 变体 | 参数 | 信噪比提升（dB） | 相对研究执行路径 Savitzky–Golay（dB） | 冻结快照去噪哈希（前缀） |\n|---|---|---|---|---|\n" + "".join(
        _row52(label, params, value, key, best_imp_52, best_rel_52)
        for (label, params, value), key in zip(rows_zh, keys_order, strict=True))
    table52_en = header_en + "".join(
        _row52(label, params, value, key, best_imp_52, best_rel_52)
        for (label, params, value), key in zip(rows_en, keys_order, strict=True))
    md_pair(
        f"""### 5.2 受控去噪变体

表 5.2 汇总五个受控去噪变体，覆盖库默认执行路径、研究执行路径、受控变体与实验开关。相对列以研究执行路径 Savitzky–Golay 为参考，正值表示更高的完整记录信噪比提升。

{table52_zh}""",
        f"""### 5.2 Controlled denoising variants

Table 5.2 summarizes the five controlled denoising variants, covering the library default path, the research execution path, controlled variants, and the experimental switch. The relative column uses research-execution Savitzky–Golay as the reference, with positive values indicating higher full-record SNR improvement.

{table52_en}""",
    )
    ablation_cell = """\
# Controlled denoising ablation: research Savitzky-Golay vs opt-in cycle spinning.
cfg_research = PAYLOAD["calibers"]["research"]["denoise"]
cfg_experimental = PAYLOAD["calibers"]["experimental_ablation"]["denoise"]
assert cfg_research["experimental_cycle_spinning"] is False
assert cfg_experimental["experimental_cycle_spinning"] is True
assert cfg_experimental["method"] == "wavelet"
den_r = denoise_with_config(NOISY, cfg_research)
den_e = denoise_with_config(NOISY, cfg_experimental)
exp_r = EXPECTED["denoise_full"]["savgol_research"]
exp_e = EXPECTED["denoise_full"]["wavelet_soft_cycle_spinning_experimental"]
imp_r = snr_improvement_db(den_r, NOISY, CLEAN)
imp_e = snr_improvement_db(den_e, NOISY, CLEAN)
assert abs(imp_r - exp_r["snr_improvement_db"]) < 1e-9
assert abs(imp_e - exp_e["snr_improvement_db"]) < 1e-9
assert den_e.shape == NOISY.shape and np.all(np.isfinite(den_e))
print(f"[ablation] research_savgol_imp_db={imp_r:.6f} experimental_cs_imp_db={imp_e:.6f} delta_db={imp_e - imp_r:+.6f} opt_in_only=True")"""
    code_shared("teaching", ablation_cell)
    md_pair(
        f"""表 5.2 与消融输出表明，实验性循环平移相对研究执行路径 Savitzky–Golay 再提高 {f6(imp_cs - ref_imp)} dB，是表内最高的完整记录信噪比提升；然而该路径需显式设置 `experimental_cycle_spinning=True`，且需要 8 次平移的去噪计算，因此只作为实验报告，研究执行路径与层级 T1/T2 仍采用 Savitzky–Golay 前端。另一方面，同一 Savitzky–Golay 方法从受控变体（函数默认参数 W=11，p=2）切换到研究执行路径（W=15，p=3）带来 {f6(imp_sg_res - imp_sg_def)} dB 的提升，说明配置层级标注对结论幅度有实质影响。""",
        f"""Table 5.2 and the ablation output show that experimental cycle spinning improves on research-execution Savitzky–Golay by a further {f6(imp_cs - ref_imp)} dB, the highest full-record SNR improvement in the table; however, this path requires explicitly setting `experimental_cycle_spinning=True` and performs eight shifted denoising passes, so it is reported only as an experiment while the research execution path and tiers T1/T2 keep the Savitzky–Golay front-end. Conversely, moving the same Savitzky–Golay method from its function-default controlled variant (W=11, p=2) to the research execution path (W=15, p=3) yields {f6(imp_sg_res - imp_sg_def)} dB, showing that configuration-layer labels materially affect the magnitude of conclusions.""",
    )

    # ---------------- Section 6, 7, references, appendix -----------------
    md_pair(
        f"""## 6 讨论与局限

1. **指标范围**：信噪比与信噪比提升衡量相对干净参考的波形保真度，并非下游事件检测或分类性能的充分统计量。窗口平滑可能降低噪声同时削弱瞬态峰值，因此本册不据表 4.1 推断检测更优；检测与分类分别在第 02、03 卷独立评估。
2. **合成证据层级**：全部结果来自单一随机种子（`{s['seed']}`）的 12 s 合成记录，包含 4 个低频基线与 16 个高斯包络事件，噪声为白高斯噪声。该证据层级为探索性合成证据，不能外推为真实传感器或真实录音上的性能声明；本册未做多随机种子重复或置信区间估计。
3. **方法假设**：Haar 小波基不具平移不变性，循环平移以 8 倍计算量近似缓解该问题，但仍是需显式开启的实验特性；小波噪声尺度由最细细节层的零中心绝对偏差中位数估计，依赖稀疏瞬态与平稳噪声假设。Savitzky–Golay 与移动平均的窗口参数会影响瞬态保留，本册仅报告配置文件中定义的五层配置标注与对应数值，不包含超参数扫描。
4. **协议与处理顺序边界**：表 4.1（完整记录）与表 4.2（[7.0, 9.0) s 片段）采用不同评测窗口，数值不可互相替代；片段内独立去噪与完整记录去噪在去除两端各 7 个采样点（共 14 个边界样本）后的内部点上逐元素相等（已由代码断言验证），边界样本最大绝对差为 {boundary_max:.6f}。若在片段上直接取完整记录去噪结果的切片，片段信噪比提升为 {full_slice_imp:.6f} dB，而窗口内独立去噪为 {f6(chain_exp['snr_improvement_db'])} dB；图 4.1 下图采用与表 4.2 一致的窗口内独立去噪。
5. **验证范围与哈希**：所有源代码切片逐字取自冻结仓库，冻结输入与清单哈希在构建时严格校验；运行单元从嵌入数据以数值容差（1e-9/1e-12）断言全部表内指标，不把跨环境重算的数组哈希与冻结快照比较；哈希等式仅用于同一运行内 T1/T2 前端输出的一致性判断（式 (11)）。""",
        f"""## 6 Discussion and Limitations

1. **Metric scope**: SNR and SNR improvement measure waveform fidelity to the clean reference and are not sufficient statistics for downstream event detection or classification. Window smoothing can reduce noise while attenuating transient peaks, so Table 4.1 does not support a claim of better detection; detection and classification are evaluated separately in Volumes 02 and 03.
2. **Synthetic evidence tier**: all results come from a single-seed (`{s['seed']}`), 12 s synthetic record with four low-frequency tones and sixteen Gaussian-envelope events under white Gaussian noise. This is exploratory synthetic evidence and cannot be extrapolated into performance claims on real sensors or recordings; no multi-seed replication or confidence intervals are reported.
3. **Method assumptions**: the Haar wavelet basis is not shift-invariant; cycle spinning mitigates this approximately at eightfold compute cost and remains an explicitly opt-in experimental feature. The wavelet noise scale is estimated by the zero-centred median absolute deviation of the finest detail level and relies on sparse transients and stationary noise. Window parameters of the moving average and Savitzky–Golay filter affect transient preservation; this volume reports only the five configuration layers defined in `config.py` and their evaluated values, without a hyperparameter sweep.
4. **Protocol and processing-order boundaries**: Table 4.1 (full record) and Table 4.2 ([7.0, 9.0) s excerpt) use different evaluation windows and are not interchangeable; window-local and full-record denoising are bitwise equal on interior samples after excluding a 7-sample margin at each end (14 boundary samples in total, verified by assertion), with maximum absolute boundary difference {boundary_max:.6f}. Slicing the full-record denoised output on the excerpt gives an SNR improvement of {full_slice_imp:.6f} dB versus {f6(chain_exp['snr_improvement_db'])} dB for window-local denoising; the lower panel of Figure 4.1 uses window-local denoising consistent with Table 4.2.
5. **Verification scope and hashes**: every source slice is verbatim from the frozen repository, and frozen inputs and manifest hashes are strictly checked at build time; runtime cells assert all table metrics from embedded data with numerical tolerances (1e-9/1e-12) and do not compare recomputed array hashes across environments with frozen snapshots; hash equality is used only for same-run front-end consistency between T1 and T2 (Eq. (11)).""",
    )
    md_pair(
        f"""## 7 结论

本册在冻结合成记录上按库默认执行路径、研究执行路径与受控变体（含需显式开启的实验变体）评估了三类去噪方法、共五种配置：研究执行路径的 Savitzky–Golay（W=15，p=3）取得 {f6(imp_sg_res)} dB 的完整记录信噪比提升，高于库默认执行路径的移动平均（{f6(imp_ma)} dB）、函数默认参数 Savitzky–Golay 受控变体（{f6(imp_sg_def)} dB）与研究参数小波受控变体（{f6(imp_wav)} dB）；[7.0, 9.0) s 链式片段的窗口内信噪比提升为 {f6(chain_imp)} dB。需显式开启的循环平移实验变体进一步提升至 {f6(imp_cs)} dB，但因其非默认且计算代价高而仅作为消融结果报告。层级 T1 与 T2 共享完全相同的去噪前端（同一运行内哈希相等），为第 02 卷隔离阈值策略提供受控前端。后续工作包括：在多个随机种子与不同噪声水平下重复评测并报告不确定性；将去噪参数与下游检测指标联合评估，考察波形保真度与检测灵敏度之间的权衡。""",
        f"""## 7 Conclusion

This volume evaluated three denoising method families across five configurations—the library default execution path, the research execution path, and controlled variants including the explicitly opt-in experimental variant—on a frozen synthetic record: research-execution Savitzky–Golay (W=15, p=3) achieved a full-record SNR improvement of {f6(imp_sg_res)} dB, above the library-default moving average ({f6(imp_ma)} dB), the function-default Savitzky–Golay controlled variant ({f6(imp_sg_def)} dB), and the research-parameter wavelet controlled variant ({f6(imp_wav)} dB); the window-local improvement on the [7.0, 9.0) s chain excerpt was {f6(chain_imp)} dB. The explicitly opt-in experimental cycle-spinning variant reached {f6(imp_cs)} dB but is reported only as an ablation result because it is non-default and computationally heavier. Tiers T1 and T2 share an identical denoising front-end (equal same-run hashes), giving Volume 02 a controlled front-end for isolating the threshold strategy. Future work includes repeating the evaluation across seeds and noise levels with reported uncertainty, and jointly evaluating denoising parameters with downstream detection metrics to study the trade-off between waveform fidelity and detection sensitivity.""",
    )
    refs_list = """\
1. Savitzky, A., & Golay, M. J. E. (1964). Smoothing and Differentiation of Data by Simplified Least Squares Procedures. *Analytical Chemistry*, 36(8), 1627–1639. DOI: [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047).
2. Donoho, D. L., & Johnstone, I. M. (1994). Ideal spatial adaptation by wavelet shrinkage. *Biometrika*, 81(3), 425–455. DOI: [10.1093/biomet/81.3.425](https://doi.org/10.1093/biomet/81.3.425).
3. Donoho, D. L. (1995). De-noising by soft-thresholding. *IEEE Transactions on Information Theory*, 41(3), 613–627. DOI: [10.1109/18.382009](https://doi.org/10.1109/18.382009).
4. Coifman, R. R., & Donoho, D. L. (1995). Translation-Invariant De-Noising. In *Wavelets and Statistics* (Lecture Notes in Statistics), Springer, 125–150. DOI: [10.1007/978-1-4612-2544-7_9](https://doi.org/10.1007/978-1-4612-2544-7_9).
5. Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. DOI: [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
6. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. DOI: [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)."""
    md_pair(
        f"## 参考文献\n\n参考文献均于 2026-12-19 通过 Crossref DOI 记录核验标题、期刊、卷期、页码与年份。\n\n{refs_list}",
        f"## References\n\nAll references were verified against Crossref DOI records on 2026-12-19 for title, venue, volume/issue, pages, and year.\n\n{refs_list}",
    )
    prov_table = slice_provenance_rows(list(slices.values()))
    md_pair(
        f"""## 附录：可复现性

- **环境与种子**：固定数据种子 `{s['seed']}`；验证环境为 Python 3.11.15、NumPy 2.2.6、SciPy 1.17.1、Matplotlib 3.11.2（CPU 默认路径）。环境单元输出 `[env]` 行与载荷哈希，数值在两种语言版本中一致。
- **嵌入载荷哈希**：冻结期望载荷 SHA-256 `{payload_sha}`；冻结信号 npz SHA-256 `{frozen['npz_sha256']}`；`noisy` 数组 `{s['noisy_sha256']}`；`clean` 数组 `{s['clean_sha256']}`。上述哈希均为冻结输入/载荷的严格校验值；重算指标以数值容差断言。
- **切片与仓库对应**（构建时由 AST 提取并校验逐字一致）：

**表 A.1.** 源切片与仓库文件对应表（file、function、行号、切片源码 SHA-256 前缀与仓库文件 SHA-256 前缀）。

{prov_table}

- **构建与验证**：本册由 `examples/builders/build_01_denoise.py` 从共享单元规格生成中英两版；构建器与 `examples/check_parity.py` 强制校验单元数/类型、切片字节一致、教学代码 AST 等价、编号一致与打印数字一致，并确认 `CHAIN 01` 行在两版中完全相同。图表与公式由人工逐张目视检查，文献 DOI 经 Crossref 人工核验；独立审查（Phase 5）记录见 `examples/README.md`。
- **验证边界**：完整重建与重跑在 macOS（CPU）完成；Windows/Linux/Colab 由静态审计 0 命中、可移植写法与 3.4 节安装说明保障，未在对应平台实测。""",
        f"""## Appendix: Reproducibility

- **Environment and seed**: fixed data seed `{s['seed']}`; verification environment Python 3.11.15, NumPy 2.2.6, SciPy 1.17.1, Matplotlib 3.11.2 (CPU default path). The environment cell prints `[env]` and payload hashes; numbers are identical across the two locales.
- **Embedded payload hashes**: frozen expectation payload SHA-256 `{payload_sha}`; frozen signal npz SHA-256 `{frozen['npz_sha256']}`; `noisy` array `{s['noisy_sha256']}`; `clean` array `{s['clean_sha256']}`. These hashes strictly identify frozen inputs/payloads; recomputed metrics are asserted with numerical tolerances.
- **Slice ↔ repository mapping** (extracted by AST at build time and verified verbatim):

**Table A.1.** Source-slice-to-repository mapping (file, function, line range, slice source SHA-256 prefix, and repository file SHA-256 prefix).

{prov_table}

- **Build and verification**: this volume is generated in Chinese and English from one shared cell specification by `examples/builders/build_01_denoise.py`; the builder and `examples/check_parity.py` enforce identical cell counts/types, byte-identical slices, AST-equal teaching code, identical numbering, and identical printed numbers, and confirm that the `CHAIN 01` line matches across locales. Figures and equations were inspected manually, references were verified manually against Crossref DOI records, and the independent Phase 5 review record is summarized in `examples/README.md`.
- **Verification boundaries**: full rebuild and re-run were performed on macOS (CPU); Windows/Linux/Colab are covered by a static audit with 0 hits, portable patterns, and the install instructions of Section 3.4, not by on-device testing.""",
    )
    env_cell = """\
# Deterministic environment and payload hash report.
import platform
import scipy
import matplotlib
print(f"[env] python={platform.python_version()} numpy={np.__version__} scipy={scipy.__version__} matplotlib={matplotlib.__version__} platform={platform.system()}")
print(f"[hashes] payload_sha256={PAYLOAD_SHA256} signal_npz_sha256={_SIGNAL_NPZ_SHA256} noisy_sha256={NOISY_SHA256} clean_sha256={CLEAN_SHA256}")"""
    code_shared("env", env_cell)

    # ---------------- Labels catalog (inserted before first use) --------
    labels_zh = {
        "xlabel_time": "时间（s）",
        "ylabel_amplitude": "幅度（任意单位）",
        "legend_noisy": "含噪信号",
        "legend_clean": "干净参考信号",
        "legend_savgol": "Savitzky–Golay（研究执行路径，W=15，p=3）",
        "legend_truth_ticks": "真实事件",
        "split_label": "训练/测试划分（6.0 s）",
        "fig41_panel_a_title": "完整记录（12 s）",
        "event_word": "事件",
        "fig42_ylabel": "信噪比提升（dB）",
        "fig42_xlabel": "去噪配置",
        "fig42_methods": [
            "移动平均\n（库默认路径，W=5）",
            "SavGol\n（受控变体，函数默认 11/2）",
            "SavGol\n（研究执行路径，W=15，p=3）",
            "小波软阈值\n（受控变体，研究参数）",
            "小波 + 循环平移\n（受控实验变体，需开启）",
        ],
    }
    labels_en = {
        "xlabel_time": "Time (s)",
        "ylabel_amplitude": "Amplitude (a.u.)",
        "legend_noisy": "Noisy signal",
        "legend_clean": "Clean reference",
        "legend_savgol": "Savitzky–Golay (research path, W=15, p=3)",
        "legend_truth_ticks": "True events",
        "split_label": "train / test split (6.0 s)",
        "fig41_panel_a_title": "Full record (12 s)",
        "event_word": "event",
        "fig42_ylabel": "SNR improvement (dB)",
        "fig42_xlabel": "Denoising configuration",
        "fig42_methods": [
            "Moving average\n(library default path, W=5)",
            "SavGol\n(controlled, function defaults 11/2)",
            "SavGol\n(research path, W=15, p=3)",
            "Wavelet soft\n(controlled, research params)",
            "Wavelet + cycle spin\n(experimental, opt-in)",
        ],
    }
    catalog_zh = "LABELS = " + json.dumps(labels_zh, ensure_ascii=False, indent=2)
    catalog_en = "LABELS = " + json.dumps(labels_en, ensure_ascii=False, indent=2)
    catalog_spec = {"kind": "code", "role": "catalog",
                    "zh": catalog_zh, "en": catalog_en, "hidden": False}
    # Place the catalog right after the palette cell.
    palette_index = next(
        i for i, spec in enumerate(specs)
        if spec["kind"] == "code" and spec["role"] == "palette")
    specs.insert(palette_index + 1, catalog_spec)

    # ---------------- Parity gates on specs ------------------------------
    check_pair_specs(specs)

    # ---------------- Verified-value registries per locale ---------------
    table41_labels = {
        "zh": ["含噪输入（基准）", "移动平均（库默认执行路径）",
               "Savitzky–Golay（受控变体，函数默认参数）",
               "Savitzky–Golay（研究执行路径）",
               "小波软阈值（受控变体：显式切换方法，研究参数）",
               "小波软阈值 + 循环平移（受控实验变体，需显式开启）"],
        "en": ["Noisy input (baseline)",
               "Moving average (library default execution path)",
               "Savitzky–Golay (controlled variant, function default parameters)",
               "Savitzky–Golay (research execution path)",
               "Wavelet soft threshold (controlled variant: explicit method switch, research parameters)",
               "Wavelet soft threshold + cycle spinning (controlled experimental variant, opt-in)"],
    }
    table42_labels = {
        "zh": ["含噪片段信噪比", "去噪片段信噪比", "信噪比提升（片段协议）"],
        "en": ["Noisy excerpt SNR", "Denoised excerpt SNR",
               "SNR improvement (excerpt protocol)"],
    }
    method_keys = ["moving_average_default", "savgol_default", "savgol_research",
                   "wavelet_soft_research",
                   "wavelet_soft_cycle_spinning_experimental"]
    params_order = [5, [11, 2], [15, 3], [3, 0.5], [3, 0.5, 8]]

    expected_table41_labels = copy.deepcopy(table41_labels)
    expected_table42_labels = copy.deepcopy(table42_labels)
    expected_method_keys = tuple(method_keys)
    expected_params_order = copy.deepcopy(params_order)
    table_headers = {
        "zh": {
            "Table 4.1": ["方法（配置层级）", "参数", "信噪比（dB）",
                          "信噪比提升（dB）"],
            "Table 4.2": ["项目", "数值（dB）"],
            "Table 5.1": ["层级", "去噪方法", "窗长/阶数", "信噪比提升（dB）",
                          "冻结快照去噪哈希（前缀）", "说明"],
            "Table 5.2": ["配置层级 / 变体", "参数", "信噪比提升（dB）",
                          "相对研究执行路径 Savitzky–Golay（dB）",
                          "冻结快照去噪哈希（前缀）"],
        },
        "en": {
            "Table 4.1": ["Method (configuration layer)", "Parameters",
                          "SNR (dB)", "SNR improvement (dB)"],
            "Table 4.2": ["Quantity", "Value (dB)"],
            "Table 5.1": ["Tier", "Denoise method", "Window / order",
                          "SNR improvement (dB)",
                          "Frozen-snapshot denoised hash (prefix)", "Note"],
            "Table 5.2": ["Layer / variant", "Parameters",
                          "SNR improvement (dB)",
                          "Relative to research-execution Savitzky–Golay (dB)",
                          "Frozen-snapshot denoised hash (prefix)"],
        },
    }

    def make_registry(locale: str) -> VerifiedValueRegistry:
        reg = VerifiedValueRegistry(
            ["Table 4.1", "Table 4.2", "Table 5.1", "Table 5.2"])
        for _tid, _header in table_headers[locale].items():
            reg.bind_header(_tid, _header)
        l41 = expected_table41_labels[locale]
        assert len(l41) == len(expected_method_keys) + 1 == 6
        reg.bind_row("Table 4.1", l41[0], [
            None, None, expected_base_snr_snapshot, 0.0])
        for key, label, params in zip(
                expected_method_keys, l41[1:], expected_params_order,
                strict=True):
            expected = expected_full_snapshot[key]
            reg.bind_row("Table 4.1", label, [
                None, params, expected["snr_denoised_db"],
                expected["snr_improvement_db"]], exact_cols=(1,))
        l42 = expected_table42_labels[locale]
        reg.bind_row("Table 4.2", l42[0], [
            None, expected_chain_live_snapshot["snr_noisy_db"]])
        reg.bind_row("Table 4.2", l42[1], [
            None, expected_chain_live_snapshot["snr_denoised_db"]])
        reg.bind_row("Table 4.2", l42[2], [
            None, expected_chain_live_snapshot["snr_improvement_db"]])
        reg.bind_row("Table 5.1", "T0", [None, None, None, 0.0, None, None])
        _research_imp = expected_full_snapshot["savgol_research"][
            "snr_improvement_db"]
        reg.bind_row("Table 5.1", "T1", [
            None, None, [15, 3], _research_imp, None, None],
            exact_cols=(2,))
        reg.bind_row("Table 5.1", "T2", [
            None, None, [15, 3], _research_imp, None, None],
            exact_cols=(2,))
        labels52 = [
            expected_labels52_snapshot[locale][key]
            for key in expected_method_keys
        ]
        assert len(labels52) == len(expected_method_keys) == len(
            expected_params_order) == 5
        assert len(set(labels52)) == 5
        for key, label, params in zip(
                expected_method_keys, labels52, expected_params_order,
                strict=True):
            value = expected_full_snapshot[key]["snr_improvement_db"]
            reg.bind_row("Table 5.2", label, [
                None, params, value, value - expected_ref_imp_snapshot, None],
                exact_cols=(1,))
        return reg

    # ---------------- Render, execute, verify ----------------------------
    books = {}
    for locale in ("zh", "en"):
        cells = []
        for spec in specs:
            text = spec[locale]
            if spec["kind"] == "md":
                cells.append(md_cell(text))
            else:
                cells.append(code_cell(text, spec["role"], hidden=spec["hidden"]))
        table_reg = make_registry(locale)
        _tc = table_reg.verify(cells)
        print(f"[table_check] {locale} verified_tables=" + ",".join(
            f"{k}:{_tc[k]}rows" for k in sorted(_tc)))
        out_path = NB_DIR / FILENAMES[locale]
        book, stats = execute_and_save(cells, out_path)
        books[locale] = book

    # Output-level parity: cell counts/types, numeric tokens, CHAIN lines.
    zh_cells = books["zh"].cells
    en_cells = books["en"].cells
    assert len(zh_cells) == len(en_cells)
    assert [c.cell_type for c in zh_cells] == [c.cell_type for c in en_cells]
    zh_tokens = numeric_token_sequence(books["zh"])
    en_tokens = numeric_token_sequence(books["en"])
    assert zh_tokens == en_tokens, "numeric tokens differ across locales"
    print("[parity] numeric tokens identical across zh/en; CHAIN lines checked by check_parity.py")
    print("[done] Volume 01 bilingual pair built")


if __name__ == "__main__":
    build()

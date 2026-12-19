#!/usr/bin/env python3
"""Build Volume 02 (event detection)."""
from __future__ import annotations

import copy

import numpy as np

from _common import (
    NB_DIR,
    GUARD_SOURCE,
    SETUP_SOURCE_COMMON,
    VerifiedValueRegistry,
    assert_close_sequence,
    assert_equal_sequence,
    assert_same_shape,
    code_cell,
    colab_badge,
    execute_and_save,
    json_payload_cell,
    load_frozen,
    md_cell,
    npz_payload_cell,
    palette_source,
    plot_style_source,
    provenance_md,
    repo_slice,
    slice_provenance_rows,
)
from toyreg import denoise as tr_denoise
from toyreg import detect as tr_detect
from toyreg import evaluate as tr_evaluate
from toyreg import pipeline as tr_pipeline

FILENAME = "02_detect.ipynb"


def f6(value: float) -> str:
    return f"{value:.6f}"


def build() -> None:
    frozen = load_frozen()
    res = frozen["results"]
    noisy = frozen["noisy"]
    clean = frozen["clean"]

    # ---------------- Build-time recomputation assertions ----------------
    tolerance = res["signal"]["tolerance_s"]
    truth_all = [e["time_s"] for e in res["events"]]
    det = res["detect"]
    denoised_T1 = tr_denoise.savgol_denoise(noisy, window=15, polyorder=3)
    assert denoised_T1.shape == noisy.shape and np.all(np.isfinite(denoised_T1))
    # Strict hash check applies to the frozen input array only.
    assert tr_pipeline.array_sha256(noisy) == res["signal"]["noisy_sha256"]
    # Same-run front-end equality for T1/T2 (not compared with frozen recomputed hashes).
    _re_t1 = tr_denoise.savgol_denoise(noisy, window=15, polyorder=3)
    assert_same_shape(_re_t1, denoised_T1, "detect.T1_frontend")
    assert_equal_sequence(_re_t1, denoised_T1, "detect.T1_frontend")
    rec = {}
    rec["T0"] = tr_evaluate.detection_metrics(
        tr_detect.fixed_threshold_detect(noisy, threshold=0.9), truth_all, tolerance)
    rec["T1"] = tr_evaluate.detection_metrics(
        tr_detect.fixed_threshold_detect(denoised_T1, threshold=0.9), truth_all, tolerance)
    t2_times, t2_thr = tr_detect.adaptive_threshold_detect(denoised_T1, mad_k=1.5)
    rec["T2"] = tr_evaluate.detection_metrics(t2_times, truth_all, tolerance)
    for tier in ("T0", "T1", "T2"):
        frozen_tier = det["tiers"][tier]
        fd = frozen_tier["detection"]
        assert len(frozen_tier["detected_s"]) == rec[tier]["n_detected"], (tier, "detected_s.length")
        for key in ("tp", "fp", "fn", "n_detected", "n_truth"):
            assert rec[tier][key] == fd[key], (tier, key)
        for key in ("precision", "recall", "f1"):
            assert abs(rec[tier][key] - fd[key]) < 1e-9, (tier, key)
    assert abs(t2_thr - det["tiers"]["T2"]["threshold"]) < 1e-9
    assert det["frontend_hash"]["T1_equals_T2"] is True
    assert det["frontend_hash"]["T0"] != det["frontend_hash"]["T1"]
    # Same-run front-end equality: two independent calls with the shared T1/T2 config.
    run_t1 = tr_denoise.savgol_denoise(noisy, window=15, polyorder=3)
    run_t2 = tr_denoise.savgol_denoise(noisy, window=15, polyorder=3)
    assert_same_shape(run_t1, run_t2, "detect.same_run")
    assert_equal_sequence(run_t1, run_t2, "detect.same_run")
    assert tr_pipeline.array_sha256(run_t1) == tr_pipeline.array_sha256(run_t2)
    assert tr_pipeline.array_sha256(run_t1) != tr_pipeline.array_sha256(noisy)

    raw_adaptive_times, raw_adaptive_thr = tr_detect.adaptive_threshold_detect(
        noisy, mad_k=1.5)
    raw_adaptive_metrics = tr_evaluate.detection_metrics(
        raw_adaptive_times, truth_all, tolerance)
    frozen_raw_adaptive = det["ablation_2x2"]["raw_adaptive"]
    assert abs(raw_adaptive_thr - frozen_raw_adaptive["threshold"]) < 1e-9
    for key in ("tp", "fp", "fn", "n_detected"):
        assert raw_adaptive_metrics[key] == frozen_raw_adaptive["detection"][key]
    for key in ("precision", "recall", "f1"):
        assert abs(raw_adaptive_metrics[key] - frozen_raw_adaptive["detection"][key]) < 1e-9

    def fp_fn_times(detected, truth):
        m = tr_evaluate.match_detections(detected, truth, tolerance)
        used_det = {i for i, j, err in m["pairs"]}
        used_truth = {j for i, j, err in m["pairs"]}
        fps = [float(detected[i]) for i in range(len(detected)) if i not in used_det]
        fns = [float(truth[j]) for j in range(len(truth)) if j not in used_truth]
        return fps, fns

    raw_fixed_times = tr_detect.fixed_threshold_detect(noisy, threshold=0.9)
    raw_fixed_metrics = tr_evaluate.detection_metrics(
        raw_fixed_times, truth_all, tolerance)
    denoised_fixed_times = tr_detect.fixed_threshold_detect(
        denoised_T1, threshold=0.9)
    denoised_fixed_metrics = tr_evaluate.detection_metrics(
        denoised_fixed_times, truth_all, tolerance)
    ablation_live = {
        "raw_fixed": {"threshold": 0.9,
                      "detected_s": [float(v) for v in raw_fixed_times],
                      "detection": raw_fixed_metrics, "frozen_tier": "T0"},
        "raw_adaptive": {"threshold": float(raw_adaptive_thr),
                         "detected_s": [float(v) for v in raw_adaptive_times],
                         "detection": raw_adaptive_metrics, "frozen_tier": None},
        "denoised_fixed": {"threshold": 0.9,
                           "detected_s": [float(v) for v in denoised_fixed_times],
                           "detection": denoised_fixed_metrics, "frozen_tier": "T1"},
        "denoised_adaptive": {"threshold": float(t2_thr),
                              "detected_s": [float(v) for v in t2_times],
                              "detection": rec["T2"], "frozen_tier": "T2"},
    }
    for _key in ("raw_fixed", "raw_adaptive", "denoised_fixed", "denoised_adaptive"):
        _live = ablation_live[_key]
        _fr = det["ablation_2x2"][_key]
        _fd = _fr["detection"]
        _lm = _live["detection"]
        assert (len(_fr["detected_s"]) == len(_live["detected_s"])
                == _fd["n_detected"] == _lm["n_detected"]), (
            _key, "ablation.detected_s_length_count")
        assert_close_sequence(_fr["detected_s"], _live["detected_s"],
                              atol=1e-12, label=f"ablation.{_key}.detected_s")
        for _field in ("tp", "fp", "fn", "n_detected", "n_truth"):
            assert _fd[_field] == _lm[_field], (_key, _field)
        for _field in ("precision", "recall", "f1"):
            assert abs(float(_fd[_field]) - float(_lm[_field])) < 1e-9, (_key, _field)
        if "threshold" in _fr:
            assert abs(float(_fr["threshold"]) - _live["threshold"]) < 1e-9, (_key, "threshold")
        if _live["frozen_tier"] is not None:
            assert abs(_live["threshold"]
                       - float(det["tiers"][_live["frozen_tier"]]["threshold"])) < 1e-12, (
                _key, "tier_threshold")
    raw_fixed_fps, raw_fixed_fns = fp_fn_times(raw_fixed_times, truth_all)
    raw_adaptive_fps, raw_adaptive_fns = fp_fn_times(raw_adaptive_times, truth_all)
    removed_fps = [t for t in raw_fixed_fps
                   if all(abs(t - u) > 1e-9 for u in raw_adaptive_fps)]
    remaining_fps = list(raw_adaptive_fps)
    assert [round(t, 3) for t in raw_fixed_fps] == [0.017, 5.966, 8.693]
    assert [round(t, 3) for t in raw_adaptive_fps] == [0.017, 5.966]
    assert [round(t, 3) for t in removed_fps] == [8.693]
    assert len(removed_fps) == 1 and len(remaining_fps) == 2 and not raw_adaptive_fns

    t1_fps, t1_fns = fp_fn_times(
        tr_detect.fixed_threshold_detect(denoised_T1, threshold=0.9), truth_all)
    t2_fps, t2_fns = fp_fn_times(t2_times, truth_all)
    assert t1_fps == [] and [round(t, 2) for t in t1_fns] == [10.85]
    assert t2_fps == [] and t2_fns == []
    missed_event_time = float(t1_fns[0])
    env_den_check = tr_detect.rms_envelope(
        denoised_T1, fs_hz=res["signal"]["fs_hz"], smooth_s=0.05)
    peak_i0 = int(round((missed_event_time - 0.1) * res["signal"]["fs_hz"]))
    peak_i1 = int(round((missed_event_time + 0.1) * res["signal"]["fs_hz"])) + 1
    missed_event_peak = float(env_den_check[peak_i0:peak_i1].max())
    assert abs(missed_event_peak - 0.840496) < 1e-6, missed_event_peak
    assert missed_event_peak < 0.9 and missed_event_peak > det["tiers"]["T2"]["threshold"]
    raw_fixed_fp_s = ", ".join(f"{t:.3f}" for t in raw_fixed_fps)
    raw_adaptive_fp_s = " and ".join(f"{t:.3f}" for t in remaining_fps)
    removed_fp_s = ", ".join(f"{t:.3f}" for t in removed_fps)
    removed_fp_count = len(removed_fps)
    raw_fixed_fp_count = len(raw_fixed_fps)
    raw_adaptive_fp_count = len(raw_adaptive_fps)

    # Chain excerpt recomputation
    cw = res["chain"]["window"]
    fs_hz_chain = float(res["signal"]["fs_hz"])
    assert isinstance(cw["i0"], int) and isinstance(cw["i1"], int)
    assert float(cw["start_s"]) == 7.0 and float(cw["end_s"]) == 9.0
    assert cw["i0"] == 7000 and cw["i1"] == 9000 and cw["n_samples"] == 2000
    assert cw["n_samples"] == cw["i1"] - cw["i0"]
    assert cw["i0"] == int(round(float(cw["start_s"]) * fs_hz_chain))
    assert cw["i1"] == int(round(float(cw["end_s"]) * fs_hz_chain))
    assert (float(cw["end_s"]) - float(cw["start_s"])) * fs_hz_chain == float(cw["n_samples"])
    chain_detect = res["chain"]["detect"]
    i0, i1 = cw["i0"], cw["i1"]
    raw_w = noisy[i0:i1]
    den_w = tr_denoise.savgol_denoise(raw_w, window=15, polyorder=3)
    env_w = tr_detect.rms_envelope(den_w, fs_hz=res["signal"]["fs_hz"], smooth_s=0.05)
    local_times = tr_detect._peaks_above(
        env_w, det["tiers"]["T2"]["threshold"], res["signal"]["fs_hz"], 0.25)
    times_w = local_times + cw["start_s"]
    truth_w = chain_detect["truth_s"]
    window_events_check = [
        e for e in res["events"] if cw["start_s"] <= e["time_s"] < cw["end_s"]]
    truth_window_check = [e["time_s"] for e in window_events_check]
    assert len(truth_window_check) == len(truth_w) == 2
    assert_close_sequence(truth_w, truth_window_check, atol=1e-12,
                          label="chain.truth_window")
    chain_metrics = tr_evaluate.detection_metrics(times_w, truth_w, tolerance)
    assert len(times_w) == len(chain_detect["detected_s"]) == 2
    assert_close_sequence(times_w, chain_detect["detected_s"], atol=1e-12,
                          label="chain.detected_s")
    assert abs(chain_metrics["f1"] - chain_detect["f1"]) < 1e-9
    assert chain_metrics["tp"] == chain_detect["tp"] == 2
    for _field in ("tp", "fp", "fn", "n_detected", "n_truth"):
        assert chain_metrics[_field] == chain_detect[_field], ("chain", _field)
    for _field in ("precision", "recall", "f1"):
        assert abs(float(chain_metrics[_field]) - float(chain_detect[_field])) < 1e-9, ("chain", _field)
    pair_errors = {int(i): float(err) for i, j, err in chain_metrics["pairs"]}
    assert set(pair_errors) == set(range(len(times_w)))
    live_errors = [pair_errors[i] for i in range(len(times_w))]
    assert len(chain_detect["errors_s"]) == len(live_errors) == 2
    assert_close_sequence(chain_detect["errors_s"], live_errors, atol=1e-9,
                          label="chain.errors_s")
    naive_times_local, naive_thr = tr_detect.adaptive_threshold_detect(
        den_w, mad_k=1.5)
    naive_times = naive_times_local + cw["start_s"]
    naive_metrics = tr_evaluate.detection_metrics(naive_times, truth_w, tolerance)
    naive_frozen = chain_detect["window_local_threshold_diagnostic"]
    diag_live = {
        "threshold": float(naive_thr),
        "detected_s": [float(v) for v in naive_times],
        "n_detected": int(naive_metrics["n_detected"]),
        "tp": int(naive_metrics["tp"]),
        "fp": int(naive_metrics["fp"]),
        "fn": int(naive_metrics["fn"]),
        "precision": float(naive_metrics["precision"]),
        "recall": float(naive_metrics["recall"]),
        "f1": float(naive_metrics["f1"]),
    }
    assert (len(naive_frozen["detected_s"]) == len(diag_live["detected_s"])
            == naive_frozen["n_detected"] == diag_live["n_detected"]
            == naive_metrics["n_detected"] == 4), "diagnostic.length_count"
    assert_close_sequence(naive_frozen["detected_s"], diag_live["detected_s"],
                          atol=1e-12, label="diagnostic.detected_s")
    for _field in ("n_detected", "tp", "fp", "fn"):
        assert naive_frozen[_field] == diag_live[_field], ("diagnostic", _field)
    for _field in ("threshold", "f1"):
        assert abs(float(naive_frozen[_field]) - diag_live[_field]) < 1e-9, ("diagnostic", _field)

    # Freeze independent expected values before any rendering/mutation stage.
    expected_snapshot = {
        "rec": copy.deepcopy(rec),
        "ablation_live": copy.deepcopy(ablation_live),
        "chain_metrics": copy.deepcopy(chain_metrics),
        "diag_live": copy.deepcopy(diag_live),
        "tier_thresholds": {"T0": 0.9, "T1": 0.9, "T2": float(t2_thr)},
    }

    # ---------------- Slices ---------------------------------------------
    slices = {
        "rms_envelope": repo_slice("detect.py", "rms_envelope"),
        "_peaks_above": repo_slice("detect.py", "_peaks_above"),
        "fixed_threshold_detect": repo_slice("detect.py", "fixed_threshold_detect"),
        "adaptive_threshold_detect": repo_slice("detect.py", "adaptive_threshold_detect"),
        "match_detections": repo_slice("evaluate.py", "match_detections"),
        "detection_metrics": repo_slice("evaluate.py", "detection_metrics"),
        "savgol_denoise": repo_slice("denoise.py", "savgol_denoise"),
        "array_sha256": repo_slice("pipeline.py", "array_sha256"),
        "diff_metadata": repo_slice("pipeline.py", "diff_metadata"),
    }

    payload_obj = {
        "expected": {
            "signal": res["signal"],
            "events": res["events"],
            "detect": res["detect"],
            "tier_metadata": res["tier_metadata"],
            "metadata_diff": res["metadata_diff"],
            "chain_window": res["chain"]["window"],
            "chain_detect": res["chain"]["detect"],
        },
        "calibers": res["calibers"],
    }
    payload_src, payload_sha = json_payload_cell(payload_obj)
    npz_src = npz_payload_cell(frozen["npz_bytes"], frozen["npz_sha256"])

    # Rendering views are deep-copied so in-place render mutations never
    # touch frozen data or the expected snapshots used by the registry.
    tiers = copy.deepcopy(det["tiers"])
    tier_metadata_render = copy.deepcopy(res["tier_metadata"])
    ablation_frozen = copy.deepcopy(det["ablation_2x2"])
    chain_detect = copy.deepcopy(res["chain"]["detect"])
    ablation = {}
    for _key in ("raw_fixed", "raw_adaptive", "denoised_fixed", "denoised_adaptive"):
        _row = copy.deepcopy(ablation_frozen[_key])
        _live = copy.deepcopy(ablation_live[_key])
        _row["detected_s"] = _live["detected_s"]
        _row["detection"] = _live["detection"]
        if _key == "raw_adaptive":
            _row["threshold"] = _live["threshold"]
        ablation[_key] = _row
    frontend = copy.deepcopy(det["frontend_hash"])
    diag = copy.deepcopy(chain_detect["window_local_threshold_diagnostic"])
    diag.update(copy.deepcopy(diag_live))
    t0d = tiers["T0"]["detection"]
    t1d = tiers["T1"]["detection"]
    t2d = tiers["T2"]["detection"]
    tau_t2_s = f6(tiers["T2"]["threshold"])
    tau_diag_s = f6(diag["threshold"])
    chain_time0, chain_time1 = chain_detect["detected_s"]
    chain_err0, chain_err1 = chain_detect["errors_s"]
    diag_match_builder = tr_evaluate.match_detections(
        diag["detected_s"], chain_detect["truth_s"], tolerance)
    used_diag = {i for i, j, err in diag_match_builder["pairs"]}
    diag_fp_times = [diag["detected_s"][i]
                     for i in range(len(diag["detected_s"])) if i not in used_diag]
    assert len(diag_fp_times) == 2
    diag_fp0, diag_fp1 = diag_fp_times

    best_tier_precision = max(tiers[t]["detection"]["precision"] for t in ("T0", "T1", "T2"))
    best_tier_recall = max(tiers[t]["detection"]["recall"] for t in ("T0", "T1", "T2"))
    best_tier_f1 = max(tiers[t]["detection"]["f1"] for t in ("T0", "T1", "T2"))
    best_abl_precision = max(ablation[k]["detection"]["precision"] for k in ablation)
    best_abl_recall = max(ablation[k]["detection"]["recall"] for k in ablation)
    best_abl_f1 = max(ablation[k]["detection"]["f1"] for k in ablation)

    def mark(value: float, best: float) -> str:
        text = f6(value)
        return f"**{text}**" if abs(value - best) < 1e-12 else text

    def tier_row(tier: str) -> str:
        d = tiers[tier]["detection"]
        meta = tier_metadata_render[tier]
        den = "none" if meta["denoise"]["method"] == "none" else "SavGol 15/3"
        if meta["detect"]["mode"] == "fixed":
            rule = "fixed"
        else:
            rule = f"adaptive (k={meta['detect']['mad_k']})"
        return (f"| {tier} | {den} | {rule} | {f6(tiers[tier]['threshold'])} | "
                f"{d['n_detected']} | {d['tp']} | {d['fp']} | {d['fn']} | "
                f"{mark(d['precision'], best_tier_precision)} | "
                f"{mark(d['recall'], best_tier_recall)} | {mark(d['f1'], best_tier_f1)} |")

    def ablation_row(key: str) -> str:
        row = ablation[key]
        d = row["detection"]
        thr = row.get("threshold")
        thr_s = f6(thr) if thr is not None else (
            f6(tiers[row["frozen_tier"]]["threshold"]) if row["frozen_tier"] else "—")
        status = row["label"]
        return (f"| {key} | {status} | {thr_s} | {d['n_detected']} | {d['tp']} | "
                f"{d['fp']} | {d['fn']} | {mark(d['precision'], best_abl_precision)} | "
                f"{mark(d['recall'], best_abl_recall)} | {mark(d['f1'], best_abl_f1)} |")

    diag_precision = diag["precision"]
    diag_recall = diag["recall"]
    chain_precision = chain_detect["precision"]
    chain_recall = chain_detect["recall"]
    best_chain_precision = max(chain_precision, diag_precision)
    best_chain_recall = max(chain_recall, diag_recall)
    best_chain_f1 = max(chain_detect["f1"], diag["f1"])

    specs: list[tuple[str, str, str]] = []

    def md(text: str) -> None:
        specs.append(("md", "md", text))

    def code(role: str, text: str, hidden: bool = False) -> None:
        specs.append(("code", role, text + ("\0hidden" if hidden else "")))

    def slice_block(key: str) -> None:
        info = slices[key]
        md(provenance_md(info, "en"))
        code("slice", info["source"])

    # ---------------- Header ---------------------------------------------
    md(f"""# 02 Event Detection in Denoised Burst Signals: Fixed and Adaptive Thresholding

{colab_badge(FILENAME)}

**Abstract.** This volume evaluates burst-event detection on the frozen synthetic 12 s record (16 events, 1 kHz, seed `{res['signal']['seed']}`) under one-to-one greedy matching with ±{tolerance:.2f} s tolerance. On raw input with a fixed threshold of 0.9 (tier T0), detection yields {t0d['n_detected']} peaks, {t0d['tp']} true positives, {t0d['fp']} false positives, and {t0d['fn']} false negatives (precision {f6(t0d['precision'])}, recall {f6(t0d['recall'])}, F1 {f6(t0d['f1'])}); research-execution Savitzky–Golay denoising with the same fixed threshold (tier T1) removes all false positives but misses one event ({t1d['n_detected']} peaks, F1 {f6(t1d['f1'])}), while the adaptive median/MAD threshold on the identical denoised front-end (tier T2, τ = {tau_t2_s}) recovers all 16 events with no false positives (F1 {f6(t2d['f1'])}). A controlled 2×2 ablation shows that both components contribute: raw + adaptive removes {removed_fp_count} of the {raw_fixed_fp_count} raw false positives while {raw_adaptive_fp_count} remain (F1 {f6(ablation['raw_adaptive']['detection']['f1'])}). The adaptive threshold is a record-level statistic: re-estimating it on the [7.0, 9.0) s chain excerpt lowers τ to {tau_diag_s} and adds two false positives, so the chain replay reuses the archived full-record T2 threshold. All results are exploratory synthetic evidence, and the module's stale docstring is handled as a prose erratum.""")
    md("""**Volume roadmap.** Section 1 formalizes event detection and fixes notation (Table 1.1); Section 2 presents the RMS envelope, fixed-threshold detection, adaptive thresholding with the stale-docstring erratum, the matching/metrics protocol, upstream helpers, and sanity checks; Section 3 documents data, protocol, configuration layers (Table 3.1), and cross-platform execution; Section 4 reports tier results and chain-excerpt diagnostics (Tables 4.1, 4.2; Figures 4.1, 4.2); Section 5 reports tier metadata diffs and the controlled 2×2 ablation (Tables 5.1, 5.2); Sections 6–7 discuss limitations and conclude; references and a reproducibility appendix follow. Environment quick view: CPU default, NumPy/SciPy/Matplotlib as preinstalled in Colab, offline re-run in seconds (Section 3.4).""")
    code("guard", GUARD_SOURCE)

    # ---------------- Section 1 ------------------------------------------
    md(f"""## 1 Introduction and Problem Definition

### 1.1 Formal task

Given a one-dimensional signal $d[n]$ (noisy raw input or denoised output) of length $N={res['signal']['n_samples']}$ and sampling rate $f_s={res['signal']['fs_hz']:.0f}$ Hz, the detector outputs a set of event-centre times $\\hat{{T}} = \\{{\\hat{{t}}_1, \\ldots, \\hat{{t}}_M\\}}$ in seconds. Evaluation compares $\\hat{{T}}$ with the known ground-truth set $T = \\{{t_1, \\ldots, t_K\\}}$ ($K={res['signal']['n_events']}$) by one-to-one greedy matching within tolerance $\\mathrm{{tol}}={tolerance:.2f}$ s and reports precision, recall, and F1. Table 1.1 lists the symbols and their code variables.

**Table 1.1.** Notation used in this volume; code variables match the implementation names.

| Symbol | Meaning | Code variable |
|---|---|---|
| $x[n]$, $d[n]$ | Input signal (raw or denoised) | `x`, `signal_T0`, `denoised_T1` |
| $E[n]$ | RMS envelope | `env`, `env_w` |
| $W_s$ | Envelope smoothing window (s) | `smooth_s` |
| $\\Delta_{{\\min}}$ | Minimum peak separation (s) | `min_distance_s` |
| $\\tau_{{\\mathrm{{fix}}}}$ | Fixed envelope threshold | `threshold`, `fixed_threshold` |
| $k$ | Adaptive MAD multiplier | `mad_k` |
| $\\mathrm{{MAD}}$ | Median absolute deviation | `mad` |
| $\\mathrm{{tol}}$ | Matching tolerance (s) | `tolerance_s` |
| $\\mathrm{{TP}},\\mathrm{{FP}},\\mathrm{{FN}}$ | Matching counts | `tp`, `fp`, `fn` |
| $P, R, F_1$ | Precision, recall, F1 score | `precision`, `recall`, `f1` |

### 1.2 Relation to prior methods

The detector uses a short-time root-mean-square envelope followed by local-maximum peak picking with a height threshold and a minimum separation, implemented with SciPy's `find_peaks` (Virtanen et al., 2020). Tiers T1 and T2 consume the research-execution Savitzky–Golay denoiser introduced in Volume 01 (Savitzky & Golay, 1964), whereas T0 uses the raw signal. The adaptive rule replaces the fixed threshold with a robust location-scale statistic based on the median and the median absolute deviation; the implementation is project-internal and its scale factor $1.4826$ is the standard Gaussian consistency constant. Signals are stored as NumPy arrays (Harris et al., 2020).

### 1.3 Contributions

1. Recompute and assert detection precision, recall, and F1 for historical tiers T0, T1, and T2 on one frozen record with explicit stage counts and matching protocol.
2. Document and preserve a stale docstring in `adaptive_threshold_detect` as a prose erratum rather than editing the source slice.
3. Separate the controlled 2×2 ablation (raw/denoised × fixed/adaptive) from frozen tiers, and report a record-level threshold policy for the chain excerpt alongside the naive window-local diagnostic.""")
    md("""**Protocol reminders fixed before prose.** Counts at different stages are labeled by their stage: $K=16$ ground-truth events, $M$ detected peaks per tier, and matched counts $\\mathrm{TP},\\mathrm{FP},\\mathrm{FN}$; these stage counts are never subtracted across tiers. Tolerance is fixed at ±0.10 s for all tiers, and the chain excerpt is reported as a separate protocol whose threshold policy is stated explicitly in Sections 3.2 and 4.3.""")

    # ---------------- Setup / data ---------------------------------------
    setup_src = SETUP_SOURCE_COMMON + "\nfrom scipy.signal import find_peaks, savgol_filter\n"
    code("setup", setup_src)
    code("style", plot_style_source())
    code("palette", palette_source())
    code("data_payload", payload_src, hidden=True)
    code("data_payload", npz_src, hidden=True)
    code("data", """\
# Data contract: shapes, finiteness, SHA-256 digests, and runtime constants.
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
print(f"[data] n_samples={NOISY.shape[0]} fs_hz={S['fs_hz']:.1f} duration_s={S['duration_s']:.1f} seed={S['seed']} n_events={S['n_events']} n_truth={len(EXPECTED['events'])} tolerance_s={S['tolerance_s']:.2f} noisy_sha256={NOISY_SHA256} payload_sha256={PAYLOAD_SHA256}")""")

    # ---------------- Section 2 ------------------------------------------
    md("""## 2 Method

### 2.1 RMS envelope

Transient bursts raise short-time energy above the baseline tones. To obtain a smooth detection statistic, the squared signal is averaged over a centered window of width $W = \\max(1, \\operatorname{round}(f_s W_s))$ samples with reflect padding and then square-rooted (Eq. (1)). Define the left reach $l = \\lfloor (W-1)/2 \\rfloor$; the implementation pads $l$ samples on the left and $W-1-l$ samples on the right (so an even window is split asymmetrically), and the sum below always contains exactly $W$ terms. In this volume $W_s=0.05$ s, hence $W=50$ samples at 1 kHz, $l=24$, and the sum runs from $k=-24$ to $k=+25$ (50 terms, not 51).

$$l = \\left\\lfloor\\frac{W-1}{2}\\right\\rfloor, \\qquad E[n] = \\sqrt{\\max\\left(\\frac{1}{W}\\sum_{k=-l}^{W-1-l} x_{\\mathrm{pad}}^2[n+k],\\ 0\\right)}.\\tag{1}$$

The envelope is non-negative and has the same length as the input; it feeds both threshold rules.""")
    slice_block("rms_envelope")
    md(f"""Design notes: reflect padding avoids artificial zero-energy dips at record boundaries. The envelope smooths event peaks slightly, which can shift detected peak times by a small fraction of the window; Section 4.3 quantifies this timing error on the chain excerpt ({chain_err0:.3f} s and {chain_err1:.3f} s for the two events).""")

    md("""### 2.2 Fixed-threshold peak detection

A fixed threshold declares a detection at each local maximum of the envelope that is at least $\\tau_{\\mathrm{fix}}$ and separated from stronger peaks by at least $\\Delta_{\\min}=0.25$ s (Eq. (2)). A peak is either a sample strictly greater than both immediate neighbors or a flat plateau of equal-valued samples bounded by strictly lower samples on both sides; following SciPy's `find_peaks`, a flat top yields a single peak index at the plateau middle (for an even-length plateau, the left-middle index: `[0, 1, 1, 0]` yields index 1). Formally, with $m$ denoting the representative index of such a local maximum or plateau-middle point,

$$\\hat{T}_{\\mathrm{fix}} = \\left\\{\\frac{m}{f_s} : E[m] \\ge \\tau_{\\mathrm{fix}},\\ E[m] \\text{ is a local maximum or plateau-middle point},\\ \\text{and no selected peak lies within } \\Delta_{\\min}\\right\\}.\\tag{2}$$

The function-default and library-default parameters are $\\tau_{\\mathrm{fix}}=0.9$, $W_s=0.05$ s, and $\\Delta_{\\min}=0.25$ s. A fixed threshold assumes a known, stationary envelope level; it is brittle when the noise floor or baseline amplitude varies across recordings or excerpts.""")
    slice_block("_peaks_above")
    slice_block("fixed_threshold_detect")
    md("""Design notes: the helper `_peaks_above` converts sample indices to seconds and applies `scipy.signal.find_peaks(height=threshold, distance=round(fs * min_distance_s))`; ties in peak height are resolved deterministically by SciPy's peak ordering. The fixed threshold is the library-default detector mode; it is retained for tiers T0 and T1.""")

    md("""### 2.3 Adaptive thresholding and docstring erratum

A data-driven threshold adapts to the record's envelope level instead of relying on a constant. The implementation estimates the envelope location by the median and its scale by the median absolute deviation (Eq. (3)), with Gaussian consistency factor $1.4826$:

$$\\tau_{\\mathrm{adpt}} = \\operatorname{median}(E) + k \\cdot 1.4826 \\cdot \\operatorname{MAD}(E), \\qquad \\operatorname{MAD}(E) = \\operatorname{median}\\left(|E - \\operatorname{median}(E)|\\right).\\tag{3}$$

Because bursts occupy a minority of samples, the median and MAD describe the baseline noise floor; the breakdown point of these estimators is 50%, unlike the mean and standard deviation, which are inflated by the very events being detected. The multiplier is $k=1.5$ as the function default of `adaptive_threshold_detect` and in both configuration dictionaries; the library default execution path selects fixed-threshold mode, whereas the research execution path selects adaptive mode (used by tier T2). Two assumptions are explicit: events occupy fewer than half of the envelope samples, and the baseline floor is approximately stationary over the record.

> **Implementation note (erratum).** The docstring of `adaptive_threshold_detect` (lines 54–55 of `toyrepo/toyreg/detect.py`) states that the threshold is *"the envelope mean plus `mad_k` standard deviations"*. The implementation (lines 69–71) computes the **median plus `mad_k * 1.4826 * MAD`**, as formalized in Eq. (3). Code is authoritative; the source slice below is reproduced verbatim and is not edited. This erratum is also recorded in `examples/baseline.md` §A.2.""")
    slice_block("adaptive_threshold_detect")
    md("""Design notes: the function returns both detected times and the scalar threshold, enabling downstream hash- and threshold-based checks. The returned threshold is a record-level statistic: applying the same function independently to a 2 s excerpt re-estimates median and MAD on that excerpt (Section 4.3 quantifies the consequence).""")

    md(f"""### 2.4 Matching and metrics

Detections and ground-truth events are matched one-to-one within tolerance $\\mathrm{{tol}}={tolerance:.2f}$ s. Candidate pairs are accepted greedily in increasing absolute time error (ties by detection index, then truth index) (Eq. (4)). Let $\\mathrm{{TP}}$ be the number of accepted pairs, $M=|\\hat{{T}}|$ the number of detections, and $K=|T|$ the number of truth events; then $\\mathrm{{FP}}=M-\\mathrm{{TP}}$ and $\\mathrm{{FN}}=K-\\mathrm{{TP}}$, and precision, recall, and F1 are given by Eq. (5).

$$\\text{{accept pairs }} (i,j) \\text{{ in ascending order of }} |\\hat{{t}}_i - t_j| \\text{{ with }} |\\hat{{t}}_i - t_j| \\le \\mathrm{{tol}},\\ i,j\\text{{ unused}}.\\tag{{4}}$$

$$P = \\frac{{\\mathrm{{TP}}}}{{\\mathrm{{TP}}+\\mathrm{{FP}}}}, \\qquad R = \\frac{{\\mathrm{{TP}}}}{{\\mathrm{{TP}}+\\mathrm{{FN}}}}, \\qquad F_1 = \\frac{{2PR}}{{P+R}}.\\tag{{5}}$$

Zero denominators yield $P=0$, $R=0$, or $F_1=0$. The greedy rule and tie-breaking are deterministic, so metric values are reproducible across platforms for identical inputs.""")
    slice_block("match_detections")
    slice_block("detection_metrics")

    md("""### 2.5 Upstream denoising front-end

Tiers T1 and T2 consume the research-execution Savitzky–Golay denoiser introduced in Volume 01 (W=15, p=3; local polynomial smoothing formalized in Volume 01 Eq. (5)); T0 consumes the raw signal. The function below is embedded verbatim from `toyreg/denoise.py` so that this volume remains independently runnable without cross-volume imports; its parameter choices are fixed by the tier metadata of Section 5.1.""")
    slice_block("savgol_denoise")
    md("""Design notes: the function-default parameters of `savgol_denoise` are W=11, p=2 (the library default execution path in Volume 01 selects the moving average instead); tiers T1 and T2 pass the research-execution values W=15, p=3 explicitly. `scipy.signal.savgol_filter` is imported in the setup cell.""")

    md("""### 2.6 Hashing and metadata-diff helpers

Tier verification reuses two small helpers from Volume 01, formalized there in Eqs. (10)–(12): `array_sha256` computes the SHA-256 of a little-endian `float64` array (used to prove that T1 and T2 share a bitwise-identical denoised front-end within the same run; frozen input arrays remain strictly manifest-checked, while recomputed results across environments are asserted with numerical tolerances), and `diff_metadata` recursively compares two tier metadata dictionaries (used to build the tier matrix from metadata rather than recall).""")
    slice_block("array_sha256")
    slice_block("diff_metadata")

    md("""### 2.7 Sanity checks

Two implementation details are checked on small deterministic arrays: the even-length envelope window ($W=50$ at 1 kHz) preserves input length and matches the explicit left/right reflection formula of Eq. (1), and the plateau rule of Eq. (2) reproduces SciPy's flat-top peak convention on `[0, 1, 1, 0]`.""")
    sanity_cell = """\
# Sanity checks: even-length RMS window formula and flat-top plateau rule.
x_even = np.arange(64, dtype=float)
W_even = 50
l_even = (W_even - 1) // 2
r_even = W_even - 1 - l_even
xp_even = np.pad(x_even ** 2, (l_even, r_even), mode="reflect")
manual_even = np.sqrt(np.array([xp_even[n:n + W_even].mean() for n in range(len(x_even))]))
env_even = rms_envelope(x_even, fs_hz=1000.0, smooth_s=0.05)
assert env_even.shape == x_even.shape
assert_close_sequence(env_even, manual_even, atol=1e-12, label="sanity.even_window")
assert W_even == 50 and l_even == 24 and r_even == 25
assert l_even + 1 + (W_even - 1 - l_even) == W_even
const_signal = np.full(101, 2.5)
env_const = rms_envelope(const_signal, fs_hz=1000.0, smooth_s=0.05)
assert env_const.shape == const_signal.shape
assert_close_sequence(env_const, np.full_like(env_const, 2.5), atol=1e-12, label="sanity.const_envelope")
flat = np.array([0.0, 1.0, 1.0, 0.0])
flat_times = _peaks_above(flat, 0.5, 1.0, 0.0)
assert flat_times.tolist() == [1.0]
print(f"[sanity] even_window_W={W_even} left={l_even} right={r_even} terms={W_even} shape_ok=True plateau_peak_times={flat_times.tolist()}")"""
    code("teaching", sanity_cell)

    # ---------------- Section 3 ------------------------------------------
    md(f"""## 3 Experimental Setup

### 3.1 Data and provenance

The frozen synthetic record of Volume 01 is reused unchanged: 12 s at 1 kHz (seed `{res['signal']['seed']}`), four low-frequency baseline tones, white Gaussian noise with standard deviation {res['signal']['noise_sigma']:.2f}, and 16 Gaussian-envelope burst events of two classes (8 train events with centre time < 6.0 s, 8 test events from 6.0 s onward). Ground-truth event times and class labels are embedded in the expectation payload. Embedded arrays are the frozen `noisy` and `clean` signals in a data-only npz (`allow_pickle=False`); npz SHA-256 `{frozen['npz_sha256']}`, noisy SHA-256 `{res['signal']['noisy_sha256']}`. Evidence tier: exploratory synthetic. The clean reference is carried only for contract consistency with Volume 01; detection metrics use no clean signal.

### 3.2 Evaluation protocol

- Detection metrics are computed on the full 12 s record against $K={res['signal']['n_events']}$ ground-truth event centre times with tolerance ±{tolerance:.2f} s and one-to-one greedy matching (Eq. (4)). All tiers use the same tolerance; no tolerance sweep is reported.
- Historical tiers are labeled by layer: T0 uses raw input with fixed threshold 0.9; T1 uses the research-execution Savitzky–Golay front-end (W=15, p=3) with the same fixed threshold 0.9; T2 uses the identical denoised front-end with the adaptive median/MAD threshold (k=1.5). Only T2 matches the research execution path; T0 and T1 are historical/controlled configurations.
- Stage counts are labeled per tier: $n_{{\\text{{truth}}}}=16$, $n_{{\\text{{detected}}}}$ per tier, and matched counts $\\mathrm{{TP}},\\mathrm{{FP}},\\mathrm{{FN}}$; counts at different stages or tiers are not subtracted from each other.
- Chain excerpt protocol (`[7.0, 9.0)`, samples 7000:9000, 2000 samples, two truth events at 7.35 s and 8.25 s): window-local Savitzky–Golay denoising is applied, the RMS envelope and peak picking run on the excerpt, and the **archived full-record T2 threshold** is reused because the adaptive threshold is a record-level median/MAD statistic (the full-record pipeline never computes it on a 2 s window). A diagnostic re-estimates median/MAD on the excerpt to show why window-local re-estimation is not used; its numbers are reported separately and never merged with the chain numbers.

### 3.3 Hyperparameters and configuration layers

**Table 3.1.** Five-layer labeling of detection parameters: function defaults, the library default execution path, the research execution path, controlled variants (including historical tiers), and diagnostic experiments. The library default execution path is the ordinary user default; the research execution path is the configuration used by this volume's frozen results and replay (not a library default); historical tiers and controlled variants are frozen ablations, and the diagnostic is reported separately.

| Layer | Parameters / configuration | Description | Evidence |
|---|---|---|---|
| Function default parameters | `rms_envelope`: smooth_s=0.05; `fixed_threshold_detect`: threshold=0.9, smooth_s=0.05, min_distance_s=0.25; `adaptive_threshold_detect`: mad_k=1.5, smooth_s=0.05, min_distance_s=0.25 | direct calls without overrides | `detect.py:6, 32-33, 50-51` |
| Library default execution path (`LIBRARY_DEFAULT_CONFIG`) | detect mode `fixed`, threshold 0.9, smooth 0.05 s, min distance 0.25 s; upstream denoise mode `moving_average` W=5 | ordinary user default configuration | `config.py:28-50` |
| Research execution path (`RESEARCH_CONFIG`) | detect mode `adaptive`, mad_k=1.5, smooth 0.05 s, min distance 0.25 s; upstream denoise `savgol` W=15, p=3 | configuration used for the recommended frozen tier T2 | `config.py:52-74` |
| Controlled variants / historical tiers | T0 raw + fixed 0.9; T1 research SavGol + fixed 0.9; T2 research SavGol + adaptive; raw + adaptive (controlled 2×2 variant) | frozen historical tiers and controlled ablation; T0 and T1 use the fixed threshold, only T2 uses the research-execution detector | `config.py:83-122`; Section 5 |
| Diagnostic experiments | re-estimate median/MAD on the 2 s chain excerpt (τ = {f6(diag['threshold'])}) instead of reusing the archived full-record T2 threshold | diagnostic only; not used by the chain and not part of any configuration | Section 4.3 |

Matching tolerance is fixed at 0.10 s across all layers (`config.py:26`).

### 3.4 Environment, cross-platform, and Colab instructions

- **Dependency matrix (tested versions)**: Python 3.11.15; NumPy 2.2.6; SciPy 1.17.1; Matplotlib 3.11.2; nbformat 5.11.1; nbclient 0.11.0; ipykernel 7.4.0. Minimum requirements: Python ≥ 3.10, NumPy ≥ 1.26, SciPy ≥ 1.11, Matplotlib ≥ 3.8; no extra pip dependencies.
- **macOS**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; CPU default.
- **Windows**: `py -3.11 -m venv .venv`, activate, then `pip install numpy scipy matplotlib` (PyPI prebuilt CPU wheels; CUDA not required).
- **Linux**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; if CJK fonts are needed by the shared style helper, run `sudo apt-get install fonts-noto-cjk` (or install `fonts-wqy-microhei`).
- **Colab**: the first code cell is a guard that installs `fonts-noto-cjk` only when `google.colab` is present; no extra Python packages are required; runs stay offline.
- **Verification boundaries**: fully rebuilt and re-run on macOS (Python 3.11.15, CPU); Windows/Linux/Colab are guaranteed by static audit (`scripts/audit_notebook.py`, 0 hits), portable patterns, and the instructions above, not by on-device testing. CPU default with fixed data seed gives identical numbers when floating-point library versions match.""")

    # ---------------- Section 4 ------------------------------------------
    md(f"""## 4 Results

### 4.1 Historical-tier detection metrics

Table 4.1 reports precision, recall, and F1 for tiers T0–T2 on the full record, with stage counts. T0 is raw input with a fixed threshold; T1 adds the research Savitzky–Golay front-end; T2 switches the threshold rule to adaptive median/MAD on the same front-end.

**Table 4.1.** Full-record detection results on {res['signal']['n_events']} ground-truth events (tolerance ±{tolerance:.2f} s, one-to-one greedy matching). Bold marks the best value per metric column (higher is better; ties bolded). Stage counts are labeled: $n_{{\\text{{truth}}}}={res['signal']['n_events']}$; $n_{{\\text{{detected}}}}$ is the tier's peak count.

| Tier | Denoise front-end | Threshold rule | $\\tau$ | $n_{{\\text{{detected}}}}$ | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
{tier_row('T0')}
{tier_row('T1')}
{tier_row('T2')}""")
    tier_cell = """\
# Recompute Table 4.1 for tiers T0-T2 from embedded data and assert frozen values.
tolerance = float(S["tolerance_s"])
truth_all = [e["time_s"] for e in EXPECTED["events"]]
signal_T0 = NOISY
signal_T1 = savgol_denoise(NOISY, window=15, polyorder=3)
signal_T2 = signal_T1
detected_T0 = fixed_threshold_detect(signal_T0, fs_hz=FS_HZ, threshold=0.9)
detected_T1 = fixed_threshold_detect(signal_T1, fs_hz=FS_HZ, threshold=0.9)
detected_T2, threshold_T2 = adaptive_threshold_detect(signal_T2, fs_hz=FS_HZ, mad_k=1.5)
tier_signals = {"T0": signal_T0, "T1": signal_T1, "T2": signal_T2}
tier_detected = {"T0": detected_T0, "T1": detected_T1, "T2": detected_T2}
tier_threshold = {"T0": 0.9, "T1": 0.9, "T2": float(threshold_T2)}
for tier in ("T0", "T1", "T2"):
    frozen = EXPECTED["detect"]["tiers"][tier]
    metrics = detection_metrics(tier_detected[tier], truth_all, tolerance)
    assert len(tier_detected[tier]) == len(frozen["detected_s"]) == frozen["detection"]["n_detected"]
    assert_close_sequence(tier_detected[tier], frozen["detected_s"], atol=1e-9, label=f"tier.{tier}.detected_s")
    assert abs(tier_threshold[tier] - frozen["threshold"]) < 1e-9
    assert tier_signals[tier].shape == NOISY.shape and np.all(np.isfinite(tier_signals[tier]))
    for key in ("tp", "fp", "fn", "n_detected", "n_truth"):
        assert metrics[key] == frozen["detection"][key]
    for key in ("precision", "recall", "f1"):
        assert abs(metrics[key] - frozen["detection"][key]) < 1e-9
    print(f"[detect] tier={tier} n_detected={metrics['n_detected']} tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']} precision={metrics['precision']:.6f} recall={metrics['recall']:.6f} f1={metrics['f1']:.6f} threshold={tier_threshold[tier]:.6f}")
assert_same_shape(signal_T1, signal_T2, "tiers.T1_T2")
assert_equal_sequence(signal_T1, signal_T2, "tiers.T1_T2")
same_run_T1_hash = array_sha256(signal_T1)
same_run_T2_hash = array_sha256(signal_T2)
assert same_run_T1_hash == same_run_T2_hash
assert array_sha256(signal_T0) == S["noisy_sha256"]
print(f"[hash] same_run T1={same_run_T1_hash} T2={same_run_T2_hash} equal=True T0_is_frozen_raw_input=True")
print("[frozen_check] table_4_1_matches_frozen=True")"""
    code("teaching", tier_cell)
    md(f"""Table 4.1 shows a monotone F1 progression across tiers. T0 detects all 16 events (recall {f6(t0d['recall'])}) but produces {t0d['fp']} false positives (precision {f6(t0d['precision'])}, F1 {f6(t0d['f1'])}). Adding the research-execution Savitzky–Golay front-end at the same fixed threshold (T1) eliminates every false positive but drops recall to {f6(t1d['recall'])} ({t1d['tp']} true positives, {t1d['fn']} false negative, the event at {missed_event_time:.2f} s), giving F1 {f6(t1d['f1'])}: noise-driven false peaks disappear while that event's denoised envelope peak reaches only {missed_event_peak:.6f}, below the fixed threshold 0.900000. Switching to the adaptive threshold on the identical denoised front-end (T2, τ = {tau_t2_s}) recovers the missed event without admitting false positives (16 true positives, F1 {f6(t2d['f1'])}). The T1→T2 change therefore isolates the threshold rule: the denoised front-end is bitwise identical, with same-run hash equality verified in Section 5.1.""")
    md(f"""### 4.2 Envelope and threshold behaviour

Figure 4.1 shows the full-record raw and denoised RMS envelopes with the two threshold rules and all 16 true event positions. The denoised envelope has a lower and less variable baseline floor than the raw envelope, which explains why a fixed threshold removes raw-noise false peaks; the adaptive threshold sits just above the denoised baseline floor. One event (10.85 s) is an explicit exception: its denoised envelope peak reaches only {missed_event_peak:.6f}, below the fixed threshold 0.900000 but above the adaptive threshold {tau_t2_s}; this is the T1 false negative recovered at T2.""")
    fig41 = """\
# Figure 4.1: full-record RMS envelopes, threshold rules, and true event markers.
t_full = np.arange(NOISY.shape[0]) / FS_HZ
env_raw = rms_envelope(NOISY, fs_hz=FS_HZ, smooth_s=0.05)
env_den = rms_envelope(signal_T1, fs_hz=FS_HZ, smooth_s=0.05)
peak_i0 = int(round((10.85 - 0.1) * FS_HZ))
peak_i1 = int(round((10.85 + 0.1) * FS_HZ)) + 1
peak_1085 = float(env_den[peak_i0:peak_i1].max())
assert abs(peak_1085 - 0.840496) < 1e-6
assert peak_1085 < tier_threshold["T0"] and peak_1085 > tier_threshold["T2"]
print(f"[figure_check] event_10.85_denoised_env_peak={peak_1085:.6f} below_fixed=True above_adaptive=True")
y_top = float(max(env_raw.max(), env_den.max())) * 1.22
fig, ax = plt.subplots(figsize=(9.0, 4.4))
ax.plot(t_full, env_raw, color=SEMANTIC_COLORS["noisy"], linestyle=":", linewidth=0.8, label="Raw envelope")
ax.plot(t_full, env_den, color=SEMANTIC_COLORS["savgol"], linestyle="-", linewidth=1.2, label="Denoised envelope (SavGol 15/3)")
ax.axhline(tier_threshold["T0"], color=SEMANTIC_COLORS["fixed_threshold"], linestyle="--", linewidth=1.2, label=f"Fixed threshold (tau={tier_threshold['T0']:.3f})")
ax.axhline(tier_threshold["T2"], color=SEMANTIC_COLORS["adaptive_threshold"], linestyle="-.", linewidth=1.3, label=f"Adaptive threshold (tau={tier_threshold['T2']:.3f})")
truth_times = [e["time_s"] for e in EXPECTED["events"]]
ax.plot(truth_times, np.full(len(truth_times), 0.94 * y_top), linestyle="none", marker="v", markersize=5.5, color=SEMANTIC_COLORS["truth"], label="True events")
ax.axvline(S["train_end_s"], color=SEMANTIC_COLORS["truth"], linestyle="--", linewidth=0.9)
ax.text(S["train_end_s"] + 0.12, 0.78 * y_top, "train / test split", fontsize=8)
ax.set_xlabel("Time (s)")
ax.set_ylabel("RMS envelope (a.u.)")
ax.set_xlim(0.0, S["duration_s"])
ax.set_ylim(0.0, y_top)
finish_ax(ax, grid_axis="both")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=8)
assert_no_glyph_warnings(fig)
show_fig(fig)"""
    code("teaching", fig41)
    md(f"""**Figure 4.1.** Full-record RMS envelopes, threshold rules, and true events. Gray dotted line: raw envelope; blue solid line: denoised envelope (Savitzky–Golay W=15, p=3); blue dashed line: fixed threshold τ={f6(tiers['T0']['threshold'])}; vermillion dash-dot line: adaptive threshold τ={f6(tiers['T2']['threshold'])}; black triangles: true event positions; black dashed vertical line: train/test split at 6.0 s. The denoised envelope lowers the baseline floor, but one event (10.85 s) is an explicit exception: its denoised envelope peak is {missed_event_peak:.6f}, below the fixed threshold {f6(tiers['T0']['threshold'])} yet above the adaptive threshold {f6(tiers['T2']['threshold'])} — precisely the T1 false negative recovered at T2. All other event peaks exceed both thresholds.""")
    md("""Figure 4.2 zooms into the [7.0, 9.0) s chain excerpt and shows the two true events, the archived full-record T2 threshold, the resulting true-positive detections, and — as a diagnostic only — the lower threshold obtained by re-estimating median/MAD on the excerpt together with its two false positives.""")
    fig42 = """\
# Figure 4.2: chain-excerpt envelope, archived T2 threshold, detections, and window-local diagnostic.
cw = EXPECTED["chain_window"]
i0, i1 = cw["i0"], cw["i1"]
t_w = np.arange(i0, i1) / FS_HZ
env_raw_w = rms_envelope(NOISY[i0:i1], fs_hz=FS_HZ, smooth_s=0.05)
env_den_w = rms_envelope(savgol_denoise(NOISY[i0:i1], window=15, polyorder=3), fs_hz=FS_HZ, smooth_s=0.05)
chain_expected = EXPECTED["chain_detect"]
chain_times = np.asarray(chain_expected["detected_s"], dtype=float)
chain_idx = np.round((chain_times - cw["start_s"]) * FS_HZ).astype(int)
diag = chain_expected["window_local_threshold_diagnostic"]
diag_times = np.asarray(diag["detected_s"], dtype=float)
diag_match = match_detections(diag_times, chain_expected["truth_s"], tolerance)
used_det = {i for i, j, err in diag_match["pairs"]}
fp_times = np.asarray([diag_times[i] for i in range(len(diag_times)) if i not in used_det])
fp_idx = np.round((fp_times - cw["start_s"]) * FS_HZ).astype(int)
fig, ax = plt.subplots(figsize=(9.0, 4.4))
ax.plot(t_w, env_raw_w, color=SEMANTIC_COLORS["noisy"], linestyle=":", linewidth=0.9, label="Raw envelope")
ax.plot(t_w, env_den_w, color=SEMANTIC_COLORS["savgol"], linestyle="-", linewidth=1.4, label="Denoised envelope")
ax.axhline(chain_expected["threshold"], color=SEMANTIC_COLORS["adaptive_threshold"], linestyle="-.", linewidth=1.3, label=f"Archived T2 threshold (tau={chain_expected['threshold']:.3f})")
ax.axhline(diag["threshold"], color="#777777", linestyle="--", linewidth=1.1, label=f"Window-local diagnostic (tau={diag['threshold']:.3f})")
for e in EXPECTED["events"]:
    if cw["start_s"] <= e["time_s"] < cw["end_s"]:
        ax.axvline(e["time_s"], color=SEMANTIC_COLORS["truth"], linestyle="--", linewidth=1.0)
        ax.text(e["time_s"] + 0.02, 1.42, f"truth {e['cls']} ({e['time_s']:.2f} s)", fontsize=8)
ax.plot(chain_times, env_den_w[chain_idx], linestyle="none", marker="o", markersize=7, markerfacecolor=SEMANTIC_COLORS["true_positive"], markeredgecolor="#000000", label="T2 true positives")
ax.plot(fp_times, env_den_w[fp_idx], linestyle="none", marker="x", markersize=8, markeredgewidth=1.8, color=SEMANTIC_COLORS["false_positive"], label="Diagnostic false positives")
ax.set_xlabel("Time (s)")
ax.set_ylabel("RMS envelope (a.u.)")
ax.set_xlim(cw["start_s"], cw["end_s"])
ax.set_ylim(0.0, 1.55)
finish_ax(ax, grid_axis="both")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=8)
assert_no_glyph_warnings(fig)
show_fig(fig)"""
    code("teaching", fig42)
    md(f"""**Figure 4.2.** Chain-excerpt [7.0, 9.0) s RMS envelopes and threshold diagnostics. Gray dotted line: raw envelope; blue solid line: denoised envelope; vermillion dash-dot line: archived full-record T2 threshold τ={tiers['T2']['threshold']:.3f}; gray dashed line: window-local diagnostic threshold τ={diag['threshold']:.3f}; blue circles: T2 true positives; black × markers: diagnostic false positives; black dashed vertical lines: true events B (7.35 s) and A (8.25 s). Reading: the archived threshold yields only the two true detections, whereas re-estimating median/MAD on the 2 s window lowers τ and admits two baseline peaks.""")
    md(f"""### 4.3 Chain excerpt and threshold-context diagnostic

Table 4.2 reports the chain excerpt under two separately labeled policies. The chain policy reuses the archived full-record T2 threshold ($\\tau={f6(chain_detect['threshold'])}$) and produces exactly the two true-positive detections at {chain_time0:.3f} s and {chain_time1:.3f} s (timing errors {chain_err0:.3f} s and {chain_err1:.3f} s) with F1 {f6(chain_detect['f1'])}; those detections match the full-record T2 detections inside `[7.0, 9.0)` s within 1e-12 s. The window-local diagnostic estimates median/MAD on the excerpt alone, gets $\\tau={f6(diag['threshold'])}$, and produces four peaks: the two true detections plus two baseline false positives at {diag_fp0:.3f} s and {diag_fp1:.3f} s (F1 {f6(diag['f1'])}). The diagnostic is not used by the chain because the adaptive threshold is a record-level statistic in the pipeline; its numbers are reported for transparency and are not merged with the chain row.

**Table 4.2.** Chain-excerpt detection ([7.0, 9.0) s, 2000 samples, two truth events at 7.35 s and 8.25 s; tolerance ±{tolerance:.2f} s). The chain row is the reported protocol; the window-local diagnostic row is informative only. Bold marks the best value per metric column (higher is better; ties bolded).

| Variant | Threshold source | $\\tau$ | $n_{{\\text{{detected}}}}$ | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| Chain replay (reported) | archived full-record T2 | {f6(chain_detect['threshold'])} | {chain_detect['n_detected']} | {chain_detect['tp']} | {chain_detect['fp']} | {chain_detect['fn']} | {mark(chain_precision, best_chain_precision)} | {mark(chain_recall, best_chain_recall)} | {mark(chain_detect['f1'], best_chain_f1)} |
| Window-local diagnostic (not used by chain) | 2 s excerpt median/MAD | {f6(diag['threshold'])} | {diag['n_detected']} | {diag['tp']} | {diag['fp']} | {diag['fn']} | {mark(diag_precision, best_chain_precision)} | {mark(diag_recall, best_chain_recall)} | {mark(diag['f1'], best_chain_f1)} |""")
    chain_cell = """\
# Chain-excerpt replay + window-local diagnostic; prints standardized CHAIN 02 line.
cw = EXPECTED["chain_window"]
assert isinstance(cw["i0"], int) and isinstance(cw["i1"], int)
assert float(cw["start_s"]) == 7.0 and float(cw["end_s"]) == 9.0
assert cw["i0"] == 7000 and cw["i1"] == 9000 and cw["n_samples"] == 2000
assert cw["n_samples"] == cw["i1"] - cw["i0"]
assert cw["i0"] == int(round(float(cw["start_s"]) * FS_HZ))
assert cw["i1"] == int(round(float(cw["end_s"]) * FS_HZ))
assert (float(cw["end_s"]) - float(cw["start_s"])) * FS_HZ == float(cw["n_samples"])
chain_expected = EXPECTED["chain_detect"]
i0, i1 = cw["i0"], cw["i1"]
raw_w = NOISY[i0:i1]
den_w = savgol_denoise(raw_w, window=15, polyorder=3)
env_w = rms_envelope(den_w, fs_hz=FS_HZ, smooth_s=0.05)
archived_threshold = EXPECTED["detect"]["tiers"]["T2"]["threshold"]
local_times = _peaks_above(env_w, archived_threshold, FS_HZ, 0.25)
chain_times_w = local_times + cw["start_s"]
truth_w = chain_expected["truth_s"]
truth_events_w = [e for e in EXPECTED["events"] if cw["start_s"] <= e["time_s"] < cw["end_s"]]
truth_from_events = [e["time_s"] for e in truth_events_w]
assert len(truth_from_events) == len(truth_w) == 2
assert_close_sequence(truth_w, truth_from_events, atol=1e-12, label="chain.truth_from_events")
chain_metrics = detection_metrics(chain_times_w, truth_w, tolerance)
assert len(chain_times_w) == len(chain_expected["detected_s"]) == 2
assert_close_sequence(chain_times_w, chain_expected["detected_s"], atol=1e-12, label="chain.detected_s")
assert abs(archived_threshold - chain_expected["threshold"]) < 1e-12
assert chain_metrics["tp"] == chain_expected["tp"] == 2
assert chain_metrics["fp"] == chain_expected["fp"] == 0
assert abs(chain_metrics["f1"] - chain_expected["f1"]) < 1e-9
pair_errors = {int(i): float(err) for i, j, err in chain_metrics["pairs"]}
assert set(pair_errors) == set(range(len(chain_times_w)))
live_errors = [pair_errors[i] for i in range(len(chain_times_w))]
assert len(chain_expected["errors_s"]) == len(live_errors) == 2
assert len(chain_expected["errors_s"]) == len(live_errors) == 2
assert_close_sequence(chain_expected["errors_s"], live_errors, atol=1e-9, label="chain.errors_s")
full_T2_in_window = [float(t) for t in EXPECTED["detect"]["tiers"]["T2"]["detected_s"] if cw["start_s"] <= t < cw["end_s"]]
assert len(full_T2_in_window) == 2
assert_close_sequence(full_T2_in_window, chain_times_w, atol=1e-12, label="chain.full_T2_in_window")
naive_local, naive_threshold = adaptive_threshold_detect(den_w, fs_hz=FS_HZ, mad_k=1.5)
naive_times_w = naive_local + cw["start_s"]
naive_metrics = detection_metrics(naive_times_w, truth_w, tolerance)
diag = chain_expected["window_local_threshold_diagnostic"]
diag_live_times = [float(v) for v in naive_times_w]
assert len(diag_live_times) == len(diag["detected_s"]) == diag["n_detected"] == naive_metrics["n_detected"] == 4, "diagnostic.length_count"
assert_close_sequence(diag_live_times, diag["detected_s"], atol=1e-12, label="diagnostic.detected_s")
assert abs(naive_threshold - diag["threshold"]) < 1e-9
assert naive_metrics["n_detected"] == diag["n_detected"]
assert naive_metrics["tp"] == diag["tp"]
assert naive_metrics["fp"] == diag["fp"] == 2
assert naive_metrics["fn"] == diag["fn"]
assert abs(naive_metrics["f1"] - diag["f1"]) < 1e-9
assert abs(naive_metrics["precision"] - diag["tp"] / (diag["tp"] + diag["fp"])) < 1e-9
assert abs(naive_metrics["recall"] - diag["tp"] / (diag["tp"] + diag["fn"])) < 1e-9
print(f"[frozen_check] chain_detect_matches_frozen=True matches_full_T2_in_window=True errors_s_match=True")
print(f"[diagnostic] threshold={naive_threshold:.6f} n_detected={naive_metrics['n_detected']} tp={naive_metrics['tp']} fp={naive_metrics['fp']} fn={naive_metrics['fn']} precision={naive_metrics['precision']:.6f} recall={naive_metrics['recall']:.6f} f1={naive_metrics['f1']:.6f}")
print(f"CHAIN 02 detect: window=[{cw['start_s']:.1f},{cw['end_s']:.1f})s tier=T2 threshold_source=full_record_T2 threshold={archived_threshold:.6f} n_truth={chain_expected['n_truth']} n_detected={chain_metrics['n_detected']} tp={chain_metrics['tp']} fp={chain_metrics['fp']} fn={chain_metrics['fn']} precision={chain_metrics['precision']:.6f} recall={chain_metrics['recall']:.6f} f1={chain_metrics['f1']:.6f} detections_s=[{chain_times_w[0]:.6f}, {chain_times_w[1]:.6f}] truth_s=[{truth_w[0]:.2f}, {truth_w[1]:.2f}]")"""
    code("teaching", chain_cell)
    md(f"""The chain replay confirms two design properties. First, because Savitzky–Golay is a local filter, the window-local denoised interior and the RMS envelope match the full-record computation for these events, so the reported detections ({chain_time0:.3f} s, {chain_time1:.3f} s) equal the full-record T2 detections inside the excerpt (asserted above); the {chain_err0:.3f} s and {chain_err1:.3f} s offsets from truth (7.35 s, 8.25 s) reflect envelope-peak smoothing and lie well within the ±{tolerance:.2f} s tolerance. Second, the diagnostic shows that estimating median/MAD on a 2 s excerpt lowers the threshold from {f6(chain_detect['threshold'])} to {f6(diag['threshold'])} and introduces two false positives; reusing the archived record-level threshold keeps the chain faithful to the full pipeline semantics.""")

    # ---------------- Section 5 ------------------------------------------
    md(f"""## 5 Ablation and Historical Evolution

### 5.1 Tier metadata diff and front-end hash

Tier metadata (`config.py:83-122`) are diffed programmatically rather than recalled. T0→T1 changes only the denoise front-end (`none`→`savgol`, W=15, p=3) while the detector configuration remains fixed at threshold 0.9; T1→T2 changes only the detector (`mode` fixed→adaptive, `fixed_threshold` 0.9 removed, `mad_k` added as 1.5) and leaves the denoised front-end untouched. The same-run hash comparison confirms that T1 and T2 share a bitwise-identical denoised output, while T0 differs; hash prefixes in the table are frozen-snapshot provenance identifiers.

**Table 5.1.** Detection-relevant historical-tier feature matrix (T0–T2). Metadata columns come from `TIER_METADATA`; metrics come from frozen results and hash prefixes are frozen-snapshot provenance values. Bold marks the best detection F1 (higher is better).

| Tier | Denoise front-end | Detect mode | Threshold rule | τ | Frozen-snapshot denoised hash (prefix) | Detection F1 |
|---|---|---|---|---|---|---|
| T0 | `none` | `fixed` | fixed 0.9 | {f6(tiers['T0']['threshold'])} | `{frontend['T0'][:16]}` | {f6(tiers['T0']['detection']['f1'])} |
| T1 | `savgol` 15/3 | `fixed` | fixed 0.9 | {f6(tiers['T1']['threshold'])} | `{frontend['T1'][:16]}` | {f6(tiers['T1']['detection']['f1'])} |
| T2 | `savgol` 15/3 | `adaptive` | median + k·1.4826·MAD, k=1.5 | {f6(tiers['T2']['threshold'])} | `{frontend['T2'][:16]}` | **{f6(tiers['T2']['detection']['f1'])}** |""")
    meta_cell = """\
# Tier metadata diff and same-run front-end hash comparison.
tier_meta = EXPECTED["tier_metadata"]
diff01 = diff_metadata(tier_meta["T0"], tier_meta["T1"])
diff12 = diff_metadata(tier_meta["T1"], tier_meta["T2"])
assert diff01 == EXPECTED["metadata_diff"]["T0_to_T1"]
assert diff12 == EXPECTED["metadata_diff"]["T1_to_T2"]
for change in diff01:
    print(f"[diff] T0->T1 path={change['path']} from={change['from']} to={change['to']}")
for change in diff12:
    print(f"[diff] T1->T2 path={change['path']} from={change['from']} to={change['to']}")
hash_expected = EXPECTED["detect"]["frontend_hash"]
assert hash_expected["T1_equals_T2"] is True and hash_expected["T0"] != hash_expected["T1"]
assert_same_shape(signal_T1, signal_T2, "tiers.T1_T2")
assert_equal_sequence(signal_T1, signal_T2, "tiers.T1_T2")
same_run_h0 = array_sha256(signal_T0)
same_run_h1 = array_sha256(signal_T1)
same_run_h2 = array_sha256(signal_T2)
assert same_run_h1 == same_run_h2 and same_run_h0 != same_run_h1
assert same_run_h0 == S["noisy_sha256"]
print(f"[hash] same_run T1={same_run_h1} T2={same_run_h2} equal=True T0_differs=True frozen_snapshot_T1_prefix={hash_expected['T1'][:16]}")
print("[frozen_check] metadata_diff_matches_frozen=True frontend_equality_flag=True")"""
    code("teaching", meta_cell)
    md(f"""The metadata diff confirms that T0→T1 changes only `denoise.*` fields (plus the description) and T1→T2 changes only `detect.*` fields (plus the description). The same-run hash comparison confirms the consequence for the detection module: T1 and T2 share the exact same input signal (same-run hash equality asserted in the cell above; the prefix shown in Table 5.1, `{frontend['T1'][:16]}…`, is the frozen-snapshot provenance value), so the F1 gain from {f6(tiers['T1']['detection']['f1'])} (T1) to {f6(tiers['T2']['detection']['f1'])} (T2) is attributable to the threshold rule, not to a changed front-end. Conversely, the T0→T1 F1 gain from {f6(tiers['T0']['detection']['f1'])} to {f6(tiers['T1']['detection']['f1'])} occurs with an unchanged detector configuration and is attributable to the denoised front-end.""")
    md(f"""### 5.2 Controlled 2×2 ablation

Table 5.2 crosses the two factors (raw versus Savitzky–Golay front-end; fixed versus adaptive threshold) on the same frozen record. Only the three diagonal/edge combinations defined as tiers T0, T1, and T2 are frozen tiers; raw + adaptive is a controlled variant introduced solely to isolate the factors.

**Table 5.2.** Controlled 2×2 detection ablation (16 ground-truth events, tolerance ±{tolerance:.2f} s). The raw + adaptive row is a controlled variant, not a historical tier. Bold marks the best value per metric column (higher is better; ties bolded).

| Variant | Status | τ | n_detected | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
{ablation_row('raw_fixed')}
{ablation_row('raw_adaptive')}
{ablation_row('denoised_fixed')}
{ablation_row('denoised_adaptive')}""")
    ablation_cell = """\
# Controlled ablation cell: recompute raw + adaptive and derive FP changes from matching.
def _fp_times(detected, truth):
    m = match_detections(detected, truth, tolerance)
    used = {i for i, j, err in m["pairs"]}
    return [float(detected[i]) for i in range(len(detected)) if i not in used]

raw_adaptive_times, raw_adaptive_threshold = adaptive_threshold_detect(NOISY, fs_hz=FS_HZ, mad_k=1.5)
raw_adaptive_metrics = detection_metrics(raw_adaptive_times, truth_all, tolerance)
frozen_raw_adaptive = EXPECTED["detect"]["ablation_2x2"]["raw_adaptive"]
for _k in ("raw_fixed", "raw_adaptive", "denoised_fixed", "denoised_adaptive"):
    _fr = EXPECTED["detect"]["ablation_2x2"][_k]
    assert len(_fr["detected_s"]) == _fr["detection"]["n_detected"] == _fr["detection"]["tp"] + _fr["detection"]["fp"], (_k, "ablation.length_count")
assert abs(float(raw_adaptive_threshold) - frozen_raw_adaptive["threshold"]) < 1e-9
assert len(raw_adaptive_times) == len(frozen_raw_adaptive["detected_s"]) == frozen_raw_adaptive["detection"]["n_detected"] == raw_adaptive_metrics["n_detected"] == 18, "ablation.raw_adaptive.length_count"
assert_close_sequence(raw_adaptive_times, frozen_raw_adaptive["detected_s"], atol=1e-12, label="ablation.raw_adaptive.detected_s")
for _k in ("tp", "fp", "fn", "n_detected"):
    assert raw_adaptive_metrics[_k] == frozen_raw_adaptive["detection"][_k], ("ablation.raw_adaptive", _k)
for _k in ("precision", "recall", "f1"):
    assert abs(raw_adaptive_metrics[_k] - frozen_raw_adaptive["detection"][_k]) < 1e-9, ("ablation.raw_adaptive", _k)
raw_fixed_fp = _fp_times(detected_T0, truth_all)
raw_adaptive_fp = _fp_times(raw_adaptive_times, truth_all)
removed_fp = [t for t in raw_fixed_fp if all(abs(t - u) > 1e-9 for u in raw_adaptive_fp)]
remaining_fp = list(raw_adaptive_fp)
assert [round(t, 3) for t in raw_fixed_fp] == [0.017, 5.966, 8.693]
assert [round(t, 3) for t in raw_adaptive_fp] == [0.017, 5.966]
assert [round(t, 3) for t in removed_fp] == [8.693]
assert len(removed_fp) == 1 and len(remaining_fp) == 2
assert raw_adaptive_metrics["fp"] == len(raw_adaptive_fp) == 2
print(f"[ablation_fp] raw_fixed_fp_s={[round(t, 3) for t in raw_fixed_fp]} raw_adaptive_fp_s={[round(t, 3) for t in raw_adaptive_fp]} removed_fp_s={[round(t, 3) for t in removed_fp]} removed_count={len(removed_fp)} remaining_count={len(remaining_fp)}")
print(f"[ablation] variant=raw_adaptive threshold={raw_adaptive_threshold:.6f} n_detected={raw_adaptive_metrics['n_detected']} tp={raw_adaptive_metrics['tp']} fp={raw_adaptive_metrics['fp']} fn={raw_adaptive_metrics['fn']} precision={raw_adaptive_metrics['precision']:.6f} recall={raw_adaptive_metrics['recall']:.6f} f1={raw_adaptive_metrics['f1']:.6f}")"""
    code("teaching", ablation_cell)
    md(f"""Table 5.2 separates the contributions of the two factors on this record. Holding the detector fixed at threshold 0.9, adding Savitzky–Golay denoising (T0→T1) raises precision from {f6(ablation['raw_fixed']['detection']['precision'])} to {f6(ablation['denoised_fixed']['detection']['precision'])} by removing all {raw_fixed_fp_count} raw false positives ({raw_fixed_fp_s} s), but lowers recall from {f6(ablation['raw_fixed']['detection']['recall'])} to {f6(ablation['denoised_fixed']['detection']['recall'])} because the event at {missed_event_time:.2f} s has a denoised envelope peak of {missed_event_peak:.6f}, below τ=0.9; net F1 rises by {f6(ablation['denoised_fixed']['detection']['f1'] - ablation['raw_fixed']['detection']['f1'])}. Holding the raw signal fixed, replacing the fixed threshold with the adaptive rule (raw_fixed→raw_adaptive) removes {removed_fp_count} of the {raw_fixed_fp_count} false positives ({removed_fp_s} s) while {raw_adaptive_fp_count} remain ({raw_adaptive_fp_s} s) and recall stays {f6(ablation['raw_adaptive']['detection']['recall'])}, raising F1 from {f6(ablation['raw_fixed']['detection']['f1'])} to {f6(ablation['raw_adaptive']['detection']['f1'])}. On the denoised front-end, the adaptive threshold (T1→T2) recovers the single missed event, raising F1 from {f6(ablation['denoised_fixed']['detection']['f1'])} to {f6(ablation['denoised_adaptive']['detection']['f1'])}. The ablation therefore supports the combined T2 configuration rather than attributing the result to either factor alone; the controlled raw + adaptive row is not a tier and is not used for tier ranking.""")
    # ---------------- Section 6, 7, refs, appendix ------------------------
    md(f"""## 6 Discussion and Limitations

1. **Single synthetic record and tolerance**: all metrics come from one seed (`{res['signal']['seed']}`), one 12 s synthetic record, 16 events, and a single tolerance of 0.10 s. No tolerance sweep, no multi-seed replication, and no confidence intervals are reported; this is exploratory synthetic evidence, and values such as F1 = 1.000000 at T2 describe 16 designed events, not expected real-world performance.
2. **Timing bias of the envelope**: the 50 ms RMS envelope smooths burst peaks; on the chain excerpt the two detections are offset by {chain_err0:.3f} s and {chain_err1:.3f} s from truth ({chain_time0:.3f} vs 7.35 s; {chain_time1:.3f} vs 8.25 s), well inside tolerance. Tighter tolerances would require a sharper statistic or peak-centre refinement, which is not evaluated here.
3. **Adaptive-threshold assumptions**: median and MAD describe the baseline floor only when events occupy fewer than half of the envelope samples and the floor is roughly stationary. The chain diagnostic shows sensitivity to context: estimating median/MAD on the 2 s excerpt lowers $\\tau$ from {f6(chain_detect['threshold'])} to {f6(diag['threshold'])} and introduces two false positives (F1 {f6(diag['f1'])}). The chain therefore reuses the archived full-record threshold; a production deployment streaming short windows would need a warm-up buffer or a causal running estimate, which this volume does not evaluate.
4. **Stale docstring policy**: `adaptive_threshold_detect` documents mean plus standard deviations while implementing median plus scaled MAD (Section 2.3). The slice is preserved verbatim and the erratum is stated in prose so that code remains the single source of truth; downstream volumes inherit the same erratum.
5. **Downstream coupling**: detection output defines the event set consumed by classification in Volume 03. Detection false negatives remove events from the conditional classification set, and false positives are unmatched; classification accuracy is conditional on matched detections and is never combined into an end-to-end score here.""")

    md(f"""## 7 Conclusion

On the frozen 12 s synthetic record (16 events, ±{tolerance:.2f} s tolerance), fixed-threshold detection on raw input yields F1 {f6(tiers['T0']['detection']['f1'])} (precision {f6(tiers['T0']['detection']['precision'])}, recall {f6(tiers['T0']['detection']['recall'])}); adding the research-execution Savitzky–Golay front-end at the same threshold yields F1 {f6(tiers['T1']['detection']['f1'])}; switching the same denoised front-end to the adaptive median/MAD threshold yields F1 {f6(tiers['T2']['detection']['f1'])} with 16 true positives, 0 false positives, and 0 false negatives. The controlled 2×2 ablation removes {removed_fp_count} of {raw_fixed_fp_count} raw false positives with adaptive thresholding alone and attributes recall recovery at T2 to the adaptive threshold combined with denoising, while the chain diagnostic illustrates why the record-level adaptive threshold is archived rather than re-estimated on a 2 s excerpt. Future work includes sliding or causal threshold estimation for streaming windows, tolerance and jitter sweeps across seeds, and joint detection–classification error analysis.""")

    refs = """\
1. Savitzky, A., & Golay, M. J. E. (1964). Smoothing and Differentiation of Data by Simplified Least Squares Procedures. *Analytical Chemistry*, 36(8), 1627–1639. DOI: [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047).
2. Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. DOI: [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
3. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. DOI: [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)."""
    md(f"## References\n\nAll references were verified against Crossref DOI records on 2026-12-19 for title, venue, volume/issue, pages, and year.\n\n{refs}")
    prov_table = slice_provenance_rows(list(slices.values()))
    md(f"""## Appendix: Reproducibility

- **Environment and seed**: fixed data seed `{res['signal']['seed']}`; verification environment Python 3.11.15, NumPy 2.2.6, SciPy 1.17.1, Matplotlib 3.11.2 (CPU default path). Frozen inputs and payloads are strictly hash-checked; recomputed metrics are asserted with numerical tolerances, and recomputed array hashes are compared only within the same run.
- **Embedded payload hashes**: frozen expectation payload SHA-256 `{payload_sha}`; frozen signal npz SHA-256 `{frozen['npz_sha256']}`; `noisy` array `{res['signal']['noisy_sha256']}`; `clean` array `{res['signal']['clean_sha256']}`.
- **Slice ↔ repository mapping** (extracted by AST at build time and verified verbatim; the stale docstring in `adaptive_threshold_detect` is intentionally preserved):

**Table A.1.** Source-slice-to-repository mapping (file, function, line range, slice source SHA-256 prefix, and repository file SHA-256 prefix).

{prov_table}

- **Build and verification**: generated by `examples/builders/build_02_detect.py`; automated build-time and runtime assertions recompute Table 4.1, Table 4.2, the controlled ablation row, metadata diffs, and same-run hashes from embedded data and frozen expectations; `CHAIN 02` is checked against Volumes 00 and 01 by `examples/check_chain.py`. Figures were inspected manually, references were verified manually against Crossref DOI records, and the independent Phase 5 review record is summarized in `examples/README.md`.
- **Verification boundaries**: full rebuild and re-run were performed on macOS (CPU); Windows/Linux/Colab are covered by a static audit with 0 hits, portable patterns, and the install instructions of Section 3.4, not by on-device testing.""")
    code("env", """\
# Deterministic environment and payload hash report.
import platform
import scipy
import matplotlib
print(f"[env] python={platform.python_version()} numpy={np.__version__} scipy={scipy.__version__} matplotlib={matplotlib.__version__} platform={platform.system()}")
print(f"[hashes] payload_sha256={PAYLOAD_SHA256} signal_npz_sha256={_SIGNAL_NPZ_SHA256} noisy_sha256={NOISY_SHA256} clean_sha256={CLEAN_SHA256}")""")

    cells = []
    for kind, role, text in specs:
        hidden = text.endswith("\0hidden")
        if hidden:
            text = text[:-len("\0hidden")]
        if kind == "md":
            cells.append(md_cell(text))
        else:
            cells.append(code_cell(text, role, hidden=hidden))

    table_reg = VerifiedValueRegistry(
        ["Table 4.1", "Table 4.2", "Table 5.1", "Table 5.2"])
    table_reg.bind_header("Table 4.1", [
        "Tier", "Denoise front-end", "Threshold rule", r"$\tau$",
        r"$n_{\text{detected}}$", "TP", "FP", "FN", "Precision", "Recall",
        "F1",
    ])
    table_reg.bind_header("Table 4.2", [
        "Variant", "Threshold source", r"$\tau$",
        r"$n_{\text{detected}}$", "TP", "FP", "FN", "Precision", "Recall",
        "F1",
    ])
    table_reg.bind_header("Table 5.1", [
        "Tier", "Denoise front-end", "Detect mode", "Threshold rule", "τ",
        "Frozen-snapshot denoised hash (prefix)", "Detection F1",
    ])
    table_reg.bind_header("Table 5.2", [
        "Variant", "Status", "τ", "n_detected", "TP", "FP", "FN",
        "Precision", "Recall", "F1",
    ])
    _exp_rec = expected_snapshot["rec"]
    _exp_abl = expected_snapshot["ablation_live"]
    _exp_chain = expected_snapshot["chain_metrics"]
    _exp_diag = expected_snapshot["diag_live"]
    _tier_thresholds = expected_snapshot["tier_thresholds"]
    # Table 4.1: full-record tiers (snapshot of live recomputed metrics)
    for _tier in ("T0", "T1", "T2"):
        _m = _exp_rec[_tier]
        if _tier == "T0":
            _front, _rule = None, None
        elif _tier == "T1":
            _front, _rule = [15, 3], None
        else:
            _front, _rule = [15, 3], [1.5]
        _exact_cols = {"T0": (3,), "T1": (1, 3),
                       "T2": (1, 2, 3)}[_tier]
        _exact_positions = ({"T2": {(3, 0): 6}}.get(_tier))
        table_reg.bind_row("Table 4.1", _tier, [
            None, _front, _rule, _tier_thresholds[_tier],
            _m["n_detected"], _m["tp"], _m["fp"], _m["fn"],
            _m["precision"], _m["recall"], _m["f1"],
        ], exact_cols=_exact_cols, exact_positions=_exact_positions,
            unit_positions={(8, 0): "", (9, 0): "", (10, 0): ""})
    # Table 4.2: chain replay + window-local diagnostic (snapshot values)
    table_reg.bind_row("Table 4.2", "Chain replay (reported)", [
        None, None, _tier_thresholds["T2"], _exp_chain["n_detected"],
        _exp_chain["tp"], _exp_chain["fp"], _exp_chain["fn"],
        _exp_chain["precision"], _exp_chain["recall"], _exp_chain["f1"],
    ], exact_cols=(2,), exact_positions={(2, 0): 6},
        unit_positions={(7, 0): "", (8, 0): "", (9, 0): ""})
    table_reg.bind_row("Table 4.2", "Window-local diagnostic (not used by chain)", [
        None, 2, _exp_diag["threshold"], _exp_diag["n_detected"],
        _exp_diag["tp"], _exp_diag["fp"], _exp_diag["fn"],
        _exp_diag["precision"], _exp_diag["recall"], _exp_diag["f1"],
    ], exact_cols=(1, 2), exact_positions={(2, 0): 6},
        unit_positions={(1, 0): "s", (7, 0): "", (8, 0): "", (9, 0): ""})
    # Table 5.1: historical-tier feature matrix
    table_reg.bind_row("Table 5.1", "T0", [
        None, None, None, 0.9, _tier_thresholds["T0"], None,
        _exp_rec["T0"]["f1"],
    ], exact_cols=(3, 4), unit_positions={(6, 0): ""})
    table_reg.bind_row("Table 5.1", "T1", [
        None, [15, 3], None, 0.9, _tier_thresholds["T1"], None,
        _exp_rec["T1"]["f1"],
    ], exact_cols=(1, 3, 4), unit_positions={(6, 0): ""})
    table_reg.bind_row("Table 5.1", "T2", [
        None, [15, 3], None, [1.4826, 1.5], _tier_thresholds["T2"], None,
        _exp_rec["T2"]["f1"],
    ], exact_cols=(1, 3, 4), exact_positions={(4, 0): 6},
        unit_positions={(6, 0): ""})
    # Table 5.2: controlled 2x2 ablation (snapshot of live recomputed values)
    for _key in ("raw_fixed", "raw_adaptive", "denoised_fixed", "denoised_adaptive"):
        _live = _exp_abl[_key]
        _m = _live["detection"]
        _exact_positions = ({(2, 0): 6}
                            if _key in ("raw_adaptive", "denoised_adaptive")
                            else None)
        table_reg.bind_row("Table 5.2", _key, [
            None, None, _live["threshold"], _m["n_detected"], _m["tp"],
            _m["fp"], _m["fn"], _m["precision"], _m["recall"], _m["f1"],
        ], exact_cols=(2,), exact_positions=_exact_positions,
            unit_positions={(7, 0): "", (8, 0): "", (9, 0): ""})
    _tc = table_reg.verify(cells)
    print("[table_check] verified_tables=" + ",".join(
        f"{k}:{_tc[k]}rows" for k in sorted(_tc)))
    out_path = NB_DIR / FILENAME
    execute_and_save(cells, out_path)
    print("[done] Volume 02 built")


if __name__ == "__main__":
    build()

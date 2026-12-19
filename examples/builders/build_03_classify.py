#!/usr/bin/env python3
"""Build Volume 03 (event classification)."""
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
from toyreg import classify as tr_classify
from toyreg import denoise as tr_denoise
from toyreg import detect as tr_detect
from toyreg import evaluate as tr_evaluate
from toyreg import pipeline as tr_pipeline

FILENAME = "03_classify.ipynb"


def f6(value: float) -> str:
    return f"{value:.6f}"


def build() -> None:
    frozen = load_frozen()
    res = frozen["results"]
    noisy = frozen["noisy"]
    clean = frozen["clean"]

    # ---------------- Build-time recomputation assertions ----------------
    Sig = res["signal"]
    tolerance = float(Sig["tolerance_s"])
    events = res["events"]
    truth_all = [e["time_s"] for e in events]
    fs_hz = float(res["signal"]["fs_hz"])
    classify_cfg = res["classify"]["config"]
    half = float(classify_cfg["feature_half_window_s"])
    band = tuple(classify_cfg["band_hz"])
    cutoff = float(classify_cfg["high_cutoff_hz"])

    denoised_T1 = tr_denoise.savgol_denoise(noisy, window=15, polyorder=3)
    t2_times, t2_threshold = tr_detect.adaptive_threshold_detect(
        denoised_T1, fs_hz=fs_hz, mad_k=1.5)
    detections = {
        "T0": tr_detect.fixed_threshold_detect(noisy, fs_hz=fs_hz, threshold=0.9),
        "T1": tr_detect.fixed_threshold_detect(denoised_T1, fs_hz=fs_hz, threshold=0.9),
        "T2": t2_times,
    }
    detection_thresholds_live = {"T0": 0.9, "T1": 0.9, "T2": float(t2_threshold)}
    detection_metrics_live = {}
    for tier in ("T0", "T1", "T2"):
        metrics = tr_evaluate.detection_metrics(
            detections[tier], truth_all, tolerance)
        frozen_d = res["detect"]["tiers"][tier]
        frozen_det = frozen_d["detection"]
        assert (len(detections[tier]) == len(frozen_d["detected_s"])
                == frozen_det["n_detected"] == metrics["n_detected"]), (
            tier, "detect.detected_s_length_count")
        assert_close_sequence(frozen_d["detected_s"], detections[tier],
                              atol=1e-12, label=f"detect.{tier}.detected_s")
        for key in ("tp", "fp", "fn", "n_detected", "n_truth"):
            assert metrics[key] == frozen_det[key], (
                tier, "detect", key, metrics[key], frozen_det[key])
        for key in ("precision", "recall", "f1"):
            assert abs(float(metrics[key]) - float(frozen_det[key])) < 1e-9, (
                tier, "detect", key)
        assert abs(float(frozen_d["threshold"])
                   - detection_thresholds_live[tier]) < 1e-9, (
            tier, "detect.threshold")
        detection_metrics_live[tier] = metrics

    signals = {"T0": noisy, "T1": denoised_T1, "T2": denoised_T1}
    datasets = {}
    classify_live = {}
    for tier in ("T0", "T1", "T2"):
        dataset = tr_classify.build_event_dataset(
            signals[tier], events, detections[tier], tolerance_s=tolerance,
            fs_hz=fs_hz, half_window_s=half, band_hz=band, high_cutoff_hz=cutoff)
        result = tr_classify.evaluate_classification(dataset)
        frozen_t = res["classify"]["tiers"][tier]
        for key in ("train_count", "test_count", "confusion_matrix",
                    "train_labels", "train_predictions", "test_labels",
                    "test_predictions"):
            assert result[key] == frozen_t[key], (tier, key)
        for key in ("weights",):
            assert len(result[key]) == len(frozen_t[key]) == 3, (tier, key)
            assert_close_sequence(result[key], frozen_t[key], atol=1e-9,
                                  label=f"tier.{tier}.{key}")
        for key in ("intercept", "train_accuracy", "test_accuracy",
                    "majority_baseline_test_accuracy"):
            assert abs(result[key] - frozen_t[key]) < 1e-9, (tier, key)
        datasets[tier] = dataset
        classify_live[tier] = result

    lda_t2_live = {
        "weights": [float(v) for v in classify_live["T2"]["weights"]],
        "intercept": float(classify_live["T2"]["intercept"]),
    }
    lda_model = res["classify"]["lda_model"]
    assert len(lda_model["weights"]) == len(lda_t2_live["weights"]) == 3, "lda_model.weights_length"
    assert_close_sequence(lda_model["weights"], lda_t2_live["weights"],
                          atol=1e-9, label="lda_model.weights_vs_live_T2")
    assert abs(float(lda_model["intercept"])
               - lda_t2_live["intercept"]) < 1e-9, "lda_model.intercept_vs_live_T2"

    # Feature stats assertion (live recomputation; also source for registry).
    stats_live = {}
    train_rows = [row for row in datasets["T2"] if row["split"] == "train"]
    for cls_name, label_id in (("A", 0), ("B", 1)):
        rows = [row["features"] for row in train_rows if row["label"] == label_id]
        arr = np.asarray(rows, dtype=float)
        frozen_stats = res["classify"]["train_feature_stats"][cls_name]
        assert len(rows) == frozen_stats["count"]
        assert_close_sequence(arr.mean(axis=0), frozen_stats["mean"], atol=1e-12,
                              label=f"stats.{cls_name}.mean")
        assert_close_sequence(arr.std(axis=0), frozen_stats["std"], atol=1e-12,
                              label=f"stats.{cls_name}.std")
        stats_live[cls_name] = {
            "mean": [float(v) for v in arr.mean(axis=0)],
            "std": [float(v) for v in arr.std(axis=0)],
            "count": len(rows),
        }

    assert res["classify"]["tiers"]["T1"]["weights"] == res["classify"]["tiers"]["T2"]["weights"]
    assert res["classify"]["tiers"]["T1"]["intercept"] == res["classify"]["tiers"]["T2"]["intercept"]
    assert res["classify"]["tiers"]["T0"]["weights"] != res["classify"]["tiers"]["T2"]["weights"]

    # Signed LDA contributions w_j * (mu_B,j - mu_A,j) from live T2 fit and stats.
    lda_weights_arr = np.asarray(lda_t2_live["weights"], dtype=float)
    mean_A = np.asarray(stats_live["A"]["mean"], dtype=float)
    mean_B = np.asarray(stats_live["B"]["mean"], dtype=float)
    contributions = lda_weights_arr * (mean_B - mean_A)
    frozen_contributions = (
        np.asarray(res["classify"]["lda_model"]["weights"], dtype=float)
        * (np.asarray(res["classify"]["train_feature_stats"]["B"]["mean"], dtype=float)
           - np.asarray(res["classify"]["train_feature_stats"]["A"]["mean"], dtype=float)))
    assert_close_sequence(contributions, frozen_contributions, atol=1e-12,
                          label="lda.contributions_live_vs_frozen")
    assert_close_sequence(contributions, [0.10097227, -2.58380742, 19.5081679],
                          atol=1e-5, label="lda.contributions")
    assert contributions[2] > abs(contributions[1]) + abs(contributions[0])
    assert abs(float(np.sum(contributions)) - 17.025333) < 1e-5

    # Training detection-centre shifts T0 vs T2 (attribution evidence).
    def _train_times(dataset):
        return {row["truth_index"]: row["time_s"] for row in dataset if row["split"] == "train"}

    train_T0 = _train_times(datasets["T0"])
    train_T1 = _train_times(datasets["T1"])
    train_T2 = _train_times(datasets["T2"])
    assert train_T1 == train_T2
    shifted_train = [k for k in train_T2 if abs(train_T0[k] - train_T2[k]) > 1e-9]
    max_shift_train = max(abs(train_T0[k] - train_T2[k]) for k in train_T2)
    assert len(shifted_train) == 7, len(shifted_train)
    assert abs(max_shift_train - 0.06) < 1e-9, max_shift_train

    # Feature-window dimension and all-zero behaviour.
    H_seconds = 0.12
    h_samples = int(round(fs_hz * H_seconds))
    assert h_samples == 120 and 2 * h_samples + 1 == 241
    zero_features = tr_classify.extract_event_features(
        np.zeros(12000, dtype=float), 6.0, fs_hz=fs_hz,
        half_window_s=H_seconds, band_hz=band, high_cutoff_hz=cutoff)
    assert abs(zero_features[0]) < 1e-12
    assert abs(zero_features[1] - 8.298755186721992) < 1e-9
    assert abs(zero_features[2]) < 1e-12

    # Chain recomputation
    cw = res["chain"]["window"]
    assert isinstance(cw["i0"], int) and isinstance(cw["i1"], int)
    assert float(cw["start_s"]) == 7.0 and float(cw["end_s"]) == 9.0
    assert cw["i0"] == 7000 and cw["i1"] == 9000 and cw["n_samples"] == 2000
    assert cw["n_samples"] == cw["i1"] - cw["i0"]
    assert cw["i0"] == int(round(float(cw["start_s"]) * float(fs_hz)))
    assert cw["i1"] == int(round(float(cw["end_s"]) * float(fs_hz)))
    assert (float(cw["end_s"]) - float(cw["start_s"])) * float(fs_hz) == float(cw["n_samples"])
    chain_detect = res["chain"]["detect"]
    chain_classify = res["chain"]["classify"]
    assert len(chain_classify["lda_weights"]) == len(res["classify"]["lda_model"]["weights"]) == len(lda_t2_live["weights"]) == 3, "chain.lda_weights_length"
    assert_close_sequence(chain_classify["lda_weights"],
                          res["classify"]["lda_model"]["weights"],
                          atol=1e-12, label="chain.lda_weights_copy")
    assert_close_sequence(chain_classify["lda_weights"], lda_t2_live["weights"],
                          atol=1e-9, label="chain.lda_weights_vs_live_T2")
    assert abs(float(chain_classify["lda_intercept"])
               - float(res["classify"]["lda_model"]["intercept"])) < 1e-12, "chain.lda_intercept_copy"
    assert abs(float(chain_classify["lda_intercept"])
               - lda_t2_live["intercept"]) < 1e-9, "chain.lda_intercept_vs_live_T2"
    i0, i1 = cw["i0"], cw["i1"]
    raw_w = noisy[i0:i1]
    den_w = tr_denoise.savgol_denoise(raw_w, window=15, polyorder=3)
    env_w = tr_detect.rms_envelope(den_w, fs_hz=fs_hz, smooth_s=0.05)
    threshold_full_T2 = float(res["detect"]["tiers"]["T2"]["threshold"])
    chain_times = tr_detect._peaks_above(env_w, threshold_full_T2, fs_hz, 0.25) + cw["start_s"]
    assert len(chain_detect["detected_s"]) == len(chain_times) == 2
    assert_close_sequence(chain_detect["detected_s"], chain_times, atol=1e-12,
                          label="chain.detected_s")
    window_events = [e for e in events if cw["start_s"] <= e["time_s"] < cw["end_s"]]
    truth_w = [e["time_s"] for e in window_events]
    assert len(chain_detect["truth_s"]) == len(truth_w) == 2
    assert_close_sequence(chain_detect["truth_s"], truth_w, atol=1e-12,
                          label="chain.truth_s")
    match_w = tr_evaluate.match_detections(chain_times, truth_w, tolerance)
    pair_errors = {int(i): float(err) for i, j, err in match_w["pairs"]}
    assert set(pair_errors) == set(range(len(chain_times)))
    live_errors = [pair_errors[i] for i in range(len(chain_times))]
    assert len(chain_detect["errors_s"]) == len(live_errors) == 2
    assert_close_sequence(chain_detect["errors_s"], live_errors, atol=1e-9,
                          label="chain.errors_s")
    weights = np.asarray(lda_t2_live["weights"], dtype=float)
    intercept = float(lda_t2_live["intercept"])
    chain_rows = []
    for det_index in sorted(range(len(chain_times)), key=lambda k: chain_times[k]):
        truth_local = None
        for i, j, err in match_w["pairs"]:
            if i == det_index:
                truth_local = j
        assert truth_local is not None
        event = window_events[truth_local]
        feats = tr_classify.extract_event_features(
            den_w, float(chain_times[det_index]) - cw["start_s"], fs_hz=fs_hz,
            half_window_s=half, band_hz=band, high_cutoff_hz=cutoff)
        score = float(np.dot(weights, np.asarray(feats)) + intercept)
        pred = int(tr_classify.predict_lda([feats], weights, intercept)[0])
        chain_rows.append({
            "time_s": float(chain_times[det_index]),
            "truth_time_s": float(event["time_s"]),
            "truth_cls": event["cls"],
            "pred_cls": "A" if pred == 0 else "B",
            "features": [float(v) for v in feats],
            "score": score,
            "pred_label": pred,
        })
    assert len(chain_rows) == len(chain_classify["events"]) == 2
    assert_same_shape(chain_rows, chain_classify["events"], "chain.events")
    for got, expected in zip(chain_rows, chain_classify["events"], strict=True):
        assert abs(got["time_s"] - expected["time_s"]) < 1e-12
        assert abs(got["truth_time_s"] - expected["truth_time_s"]) < 1e-12
        assert got["truth_cls"] == expected["truth_cls"]
        assert got["pred_cls"] == expected["pred_cls"]
        assert abs(got["score"] - expected["score"]) < 1e-9
        assert len(got["features"]) == len(expected["features"]) == 3, "chain.event.features_length"
        assert_close_sequence(got["features"], expected["features"], atol=1e-12,
                              label="chain.event.features")
    for expected in chain_classify["events"]:
        full_row = [r for r in datasets["T2"] if r["truth_index"] == expected["truth_index"]]
        assert len(full_row) == 1
        assert_close_sequence(expected["features"], full_row[0]["features"],
                              atol=1e-12, label="chain.features.t2_dataset")
    live_scores = [row["score"] for row in chain_rows]
    live_features = [row["features"] for row in chain_rows]
    live_times = [row["time_s"] for row in chain_rows]
    live_truth_labels = [row["truth_cls"] for row in chain_rows]
    live_pred_labels = [row["pred_cls"] for row in chain_rows]
    chain_accuracy = sum(1 for row in chain_rows
                         if row["truth_cls"] == row["pred_cls"]) / len(chain_rows)
    assert (chain_classify["n_events"] == len(chain_rows)
            == len(chain_classify["events"])
            == len(chain_classify["times_s"])
            == len(chain_classify["features"])
            == len(chain_classify["scores"])
            == len(chain_classify["true_labels"])
            == len(chain_classify["pred_labels"]) == 2), "chain.count_length_mismatch"
    assert len(chain_classify["scores"]) == len(live_scores) == 2
    assert_close_sequence(chain_classify["scores"], live_scores, atol=1e-9,
                          label="chain.scores")
    assert len(chain_classify["features"]) == len(live_features) == 2
    assert_same_shape(chain_classify["features"], live_features, "chain.features")
    for exp_row, got_row in zip(chain_classify["features"], live_features, strict=True):
        assert len(exp_row) == len(got_row) == 3, "chain.features.row_length"
        assert_close_sequence(exp_row, got_row, atol=1e-12,
                              label="chain.features.row")
    assert_close_sequence(chain_classify["times_s"], live_times, atol=1e-12,
                          label="chain.times_s")
    assert_equal_sequence(list(chain_classify["true_labels"]), live_truth_labels,
                          "chain.true_labels")
    assert_equal_sequence(list(chain_classify["pred_labels"]), live_pred_labels,
                          "chain.pred_labels")
    assert abs(chain_classify["accuracy"] - chain_accuracy) < 1e-9

    # Freeze independent expected snapshots before any rendering/mutation.
    expected_snapshot = {
        "stats_live": copy.deepcopy(stats_live),
        "lda_t2_live": copy.deepcopy(lda_t2_live),
        "classify_live": copy.deepcopy(classify_live),
        "detection_metrics_live": copy.deepcopy(detection_metrics_live),
        "contributions": [float(v) for v in contributions],
        "chain_rows": copy.deepcopy(chain_rows),
        "shifted_train_count": int(len(shifted_train)),
        "train_t2_count": int(len(train_T2)),
        "max_shift_train": float(max_shift_train),
    }

    # ---------------- Slices ---------------------------------------------
    slices = {
        "extract_event_features": repo_slice("classify.py", "extract_event_features"),
        "fit_lda": repo_slice("classify.py", "fit_lda"),
        "predict_lda": repo_slice("classify.py", "predict_lda"),
        "build_event_dataset": repo_slice("classify.py", "build_event_dataset"),
        "evaluate_classification": repo_slice("classify.py", "evaluate_classification"),
        "match_detections": repo_slice("evaluate.py", "match_detections"),
        "savgol_denoise": repo_slice("denoise.py", "savgol_denoise"),
        "rms_envelope": repo_slice("detect.py", "rms_envelope"),
        "_peaks_above": repo_slice("detect.py", "_peaks_above"),
        "fixed_threshold_detect": repo_slice("detect.py", "fixed_threshold_detect"),
        "adaptive_threshold_detect": repo_slice("detect.py", "adaptive_threshold_detect"),
    }

    payload_obj = {
        "expected": {
            "signal": res["signal"],
            "events": events,
            "detect_tiers": res["detect"]["tiers"],
            "classify": res["classify"],
            "tier_metadata": res["tier_metadata"],
            "chain_window": res["chain"]["window"],
            "chain_detect": res["chain"]["detect"],
            "chain_classify": res["chain"]["classify"],
        },
        "calibers": res["calibers"],
    }
    payload_src, payload_sha = json_payload_cell(payload_obj)
    npz_src = npz_payload_cell(frozen["npz_bytes"], frozen["npz_sha256"])

    # Rendering views are deep copies isolated from frozen data and snapshots.
    cls_tiers = copy.deepcopy(res["classify"]["tiers"])
    stats = copy.deepcopy(res["classify"]["train_feature_stats"])
    lda = copy.deepcopy(res["classify"]["lda_model"])
    detect_tiers = copy.deepcopy(res["detect"]["tiers"])
    headline = cls_tiers["T2"]
    feature_names = copy.deepcopy(res["classify"]["feature_names"])

    def stat_row(feature_index: int) -> str:
        name = feature_names[feature_index]
        units = ["a.u.", "Hz", "dimensionless"] [feature_index]
        a = stats["A"]
        b = stats["B"]
        return (f"| `{name}` ({units}) | "
                f"{f6(a['mean'][feature_index])} ± {f6(a['std'][feature_index])} | "
                f"{f6(b['mean'][feature_index])} ± {f6(b['std'][feature_index])} |")

    best_train_accuracy = max(cls_tiers[t]["train_accuracy"] for t in ("T0", "T1", "T2"))
    best_test_accuracy = max(cls_tiers[t]["test_accuracy"] for t in ("T0", "T1", "T2"))
    best_majority_baseline = max(cls_tiers[t]["majority_baseline_test_accuracy"] for t in ("T0", "T1", "T2"))

    def mark_best(value: float, best: float) -> str:
        text = f6(value)
        return f"**{text}**" if abs(value - best) < 1e-12 else text

    def tier_classify_row(tier: str) -> str:
        c = classify_live[tier]
        d = detection_metrics_live[tier]
        note = {
            "T0": "raw signal + fixed threshold; 7/8 train detection centres shift vs T2 (max 0.06 s); 3 unmatched false positives excluded",
            "T1": "research SavGol + fixed threshold; one test event missed (test n=7)",
            "T2": "research SavGol + adaptive threshold; recommended tier; all 16 events matched",
        }[tier]
        return (f"| {tier} | {d['n_detected']} / {d['tp']} / {d['fp']} / {d['fn']} | "
                f"{c['train_count']} | {c['test_count']} | "
                f"{mark_best(c['train_accuracy'], best_train_accuracy)} | "
                f"{mark_best(c['test_accuracy'], best_test_accuracy)} | "
                f"{mark_best(c['majority_baseline_test_accuracy'], best_majority_baseline)} | {note} |")

    chain_table_rows = "".join(
        f"| {ev['truth_time_s']:.2f} | {ev['time_s']:.3f} | {ev['truth_cls']} | "
        f"`[{ev['features'][0]:.6f}, {ev['features'][1]:.6f}, {ev['features'][2]:.6f}]` | "
        f"{ev['score']:.6f} | {ev['pred_cls']} |\n"
        for ev in chain_rows
    ).strip("\n")

    specs: list[tuple[str, str, str, bool]] = []

    def md(text: str) -> None:
        specs.append(("md", "md", text, False))

    def code(role: str, text: str, hidden: bool = False) -> None:
        specs.append(("code", role, text, hidden))

    def slice_block(key: str) -> None:
        info = slices[key]
        md(provenance_md(info, "en"))
        code("slice", info["source"])

    # ---------------- Header ---------------------------------------------
    md(f"""# 03 Classification of Detected Burst Events: Features and Closed-Form Linear Discriminant Analysis

{colab_badge(FILENAME)}

**Abstract.** This volume classifies burst events detected on the frozen synthetic 12 s record from three windowed features per event: peak amplitude, Hann-windowed dominant frequency, and high-band energy ratio. Evaluation is conditional on tier T2 detection output and one-to-one ground-truth matching within ±{tolerance:.2f} s, with 8 training events (< 6.0 s) and 8 test events (≥ 6.0 s). On the T2 matched set, closed-form Fisher LDA (weights [{f6(lda['weights'][0])}, {f6(lda['weights'][1])}, {f6(lda['weights'][2])}], intercept {f6(lda['intercept'])}) reaches test accuracy {f6(headline['test_accuracy'])} (8/8; confusion matrix {headline['confusion_matrix']}) against a majority baseline of {f6(headline['majority_baseline_test_accuracy'])}, with the high-band energy ratio providing the largest signed mean-difference contribution (+{f6(contributions[2])} vs {f6(contributions[1])} for dominant frequency and +{f6(contributions[0])} for peak amplitude). Per-tier conditional protocols also reach test accuracy {f6(cls_tiers['T0']['test_accuracy'])} on different matched subsets (n=8, 7, 8) that are reported separately and never pooled; all results are exploratory synthetic evidence with classes separable by construction, and the stale upstream docstring is handled as a prose erratum (Volume 02 §2.3).""")
    md("""**Volume roadmap.** Section 1 formalizes conditional event classification and fixes notation (Table 1.1); Section 2 presents event-window feature extraction (Table 2.1), closed-form LDA, dataset assembly/evaluation, and upstream slices; Section 3 documents data, conditional protocol, configuration layers (Table 3.1), and cross-platform execution; Section 4 reports feature summaries, signed LDA contributions, decision behaviour, and chain-excerpt predictions (Tables 4.1–4.3, Figure 4.1); Section 5 reports per-tier conditional classification and detection-centre attribution (Table 5.1); Sections 6–7 discuss limitations and conclude; references and a reproducibility appendix follow. Environment quick view: CPU default, NumPy/SciPy/Matplotlib as preinstalled in Colab, offline re-run in seconds (Section 3.4).""")
    code("guard", GUARD_SOURCE)

    # ---------------- Section 1 ------------------------------------------
    md(f"""## 1 Introduction and Problem Definition

### 1.1 Formal task

Given a denoised signal $d[n]$ and a set of detected event times $\\hat{{T}} = \\{{\\hat{{t}}_1, \\ldots, \\hat{{t}}_M\\}}$ produced by a detection tier, the classifier extracts a feature vector $\\mathbf{{x}}_w \\in \\mathbb{{R}}^3$ for each matched event and predicts a binary class label $y \\in \\{{0, 1\\}}$, where 0 denotes class A and 1 denotes class B. The task is **conditional**: inputs are the matched detections of a given tier within tolerance $\\mathrm{{tol}}={tolerance:.2f}$ s, so unmatched false positives are not classified and missed events are absent. Training uses events whose ground-truth centre time is below 6.0 s (8 events) and testing uses events from 6.0 s onward (8 events). Table 1.1 lists symbols and code variables.

**Table 1.1.** Notation used in this volume; code variables match the implementation names.

| Symbol | Meaning | Code variable |
|---|---|---|
| $d[n]$ | Denoised signal of the upstream tier | `signal_T1`, `den_w` |
| $\\hat{{t}}_k$ | Detected event time (s) | `time_s`, `detected_s` |
| $H$ | Feature half-window in seconds | `half_window_s` |
| $h$ | Feature half-window in samples, $h=\\operatorname{{round}}(f_s H)$ | `half` (computed in `extract_event_features`) |
| $\\mathbf{{x}}_w$ | Three-dimensional feature vector | `features` |
| $A$ | Peak amplitude feature | `peak_amplitude` |
| $f^*$ | Dominant frequency feature | `dominant_frequency_hz` |
| $R$ | High-band energy ratio feature | `high_band_energy_ratio` |
| $\\mu_c$ | Class-$c$ feature mean | `mean0`, `mean1` |
| $\\mathbf{{S}}_W$ | Pooled within-class covariance | `pooled` |
| $\\mathbf{{w}}, b$ | LDA weights and intercept | `weights`, `intercept` |
| $z, \\hat{{y}}$ | Decision score and predicted label | `scores`, `pred_label` |

### 1.2 Relation to prior methods

Linear discriminant analysis goes back to Fisher's linear combination of measurements that maximizes between-class separation relative to within-class variation (Fisher, 1936); this volume uses the standard two-class closed-form solution under Gaussian equal-covariance assumptions. The upstream denoising and detection stages are those of Volumes 01 and 02 (Savitzky & Golay, 1964; Virtanen et al., 2020), and arrays are NumPy arrays (Harris et al., 2020). The three spectral-temporal features are simple project-internal descriptors (peak amplitude, dominant frequency, high-band energy ratio) chosen to be interpretable on the synthetic bursts; they are not claimed as novel features.

### 1.3 Contributions

1. Define and implement three windowed event features with explicit units and window conventions, and report train-split class summaries under the research execution path.
2. Fit and evaluate a closed-form two-class LDA model conditional on tier T2 detections, with full model coefficients, confusion matrix, and majority baseline reported for n=8 test events.
3. Report per-tier conditional classification on T0/T1/T2 matched subsets as separate protocols (T1 excludes one test event) without pooling, and verify chain-excerpt predictions against the Volume 00 replay.""")
    md("""**Conditional-task reminder.** Classification accuracy in this volume is not an end-to-end detection-plus-classification score: it is computed only on detections that matched a ground-truth event within tolerance. Tier T0 contributes 16 matched events plus 3 unmatched false positives (excluded); tier T1 contributes 15 matched events (one missed test event absent); tier T2 contributes all 16 events. Because the matched subsets differ, per-tier accuracies are never merged into a single number.""")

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
EVENTS = EXPECTED["events"]
NOISY_SHA256 = _digest(NOISY)
CLEAN_SHA256 = _digest(CLEAN)
assert NOISY.shape == (S["n_samples"],) and CLEAN.shape == (S["n_samples"],)
assert np.all(np.isfinite(NOISY)) and np.all(np.isfinite(CLEAN))
assert NOISY_SHA256 == S["noisy_sha256"] and CLEAN_SHA256 == S["clean_sha256"]
n_train = sum(e["split"] == "train" for e in EVENTS)
n_test = sum(e["split"] == "test" for e in EVENTS)
assert n_train == 8 and n_test == 8
print(f"[data] n_samples={NOISY.shape[0]} fs_hz={S['fs_hz']:.1f} duration_s={S['duration_s']:.1f} seed={S['seed']} n_events={len(EVENTS)} n_train={n_train} n_test={n_test} tolerance_s={S['tolerance_s']:.2f} noisy_sha256={NOISY_SHA256} payload_sha256={PAYLOAD_SHA256}")""")

    # ---------------- Section 2 ------------------------------------------
    md("""## 2 Method

### 2.1 Event windowing and feature extraction

Each matched detection $\\hat{t}_k$ defines a window centred at sample $c_k = \\operatorname{round}(f_s \\hat{t}_k)$. The window half-length is $H = 0.12$ s in the research execution path (the `extract_event_features` function default is 0.10 s), i.e. $h = \\operatorname{round}(f_s H) = 120$ samples at 1 kHz, giving a 241-sample window clipped to the record bounds (Eq. (1)). Three features are computed from the window $x_w$: peak absolute amplitude (Eq. (2)); dominant frequency, the frequency bin with largest Hann-tapered rFFT magnitude inside band $B=[5, 80]$ Hz (Eq. (3)); and high-band energy ratio, the share of in-band rFFT energy at or above $f_c=30$ Hz (Eq. (4)).

$$x_w[j] = d\\left[c_k + j\\right], \\qquad j = -h,\\ldots,h, \\qquad h = \\operatorname{round}(f_s H).\\tag{1}$$

$$A = \\max_j |x_w[j]|.\\tag{2}$$

$$X(f) = \\left|\\sum_j x_w[j]\\,h_{\\mathrm{hann}}[j]\\,e^{-i 2\\pi f j / f_s}\\right|, \\qquad f^* = \\arg\\max_{f \\in B} X(f),\\tag{3}$$

$$R = \\frac{\\sum_{f \\in B,\\ f \\ge f_c} |X(f)|^2}{\\sum_{f \\in B} |X(f)|^2}.\\tag{4}$$

Here $h_{\\mathrm{hann}}[j]$ is a Hann taper of the same length as $x_w$. The high-band energy ratio has a zero-energy guard: it returns 0 when the total in-band energy is zero. On an all-zero window, peak amplitude is 0, the ratio is 0, and the dominant frequency still resolves to the first in-band rFFT bin (8.298755 Hz for a 241-sample window at 1 kHz) because the argmax over an all-zero band-magnitude array returns index 0. The three features have different units and scales (amplitude in a.u., frequency in Hz, ratio in $[0,1]$), and no standardization is applied; `fit_lda` solves the pooled-covariance system directly. Table 2.1 summarizes the feature definitions.

**Table 2.1.** Event feature definitions in `FEATURE_NAMES` order. All features use the same window of half-length $H=0.12$ s ($h=120$ samples, 241-sample window) centred at the detected event time.

| Feature | Definition | Units | Expected role |
|---|---|---|---|
| `peak_amplitude` | Eq. (2), max absolute window amplitude | a.u. | general amplitude descriptor (weakly discriminative here) |
| `dominant_frequency_hz` | Eq. (3), argmax Hann-tapered rFFT magnitude in 5–80 Hz | Hz | carrier-frequency descriptor |
| `high_band_energy_ratio` | Eq. (4), in-band energy share at $f \\ge 30$ Hz | dimensionless, $[0,1]$ | dominant LDA separation feature in this dataset |""")
    slice_block("extract_event_features")
    md("""Design notes: the rFFT frequency resolution is f_s/(2h+1) = 1000/241 ≈ 4.15 Hz at H=0.12 s and 1 kHz, so dominant frequencies lie on a discrete bin grid; the Hann taper reduces spectral leakage. Window bounds are clipped at record ends, which does not affect the evaluated events (all centres are at least 0.33 s from the excerpt edges).""")
    check_cell = """\
# Verify window dimensions (H in seconds vs h in samples) and all-zero feature behaviour.
H_seconds = 0.12
h_samples = int(round(FS_HZ * H_seconds))
assert h_samples == 120 and 2 * h_samples + 1 == 241
zero_features = extract_event_features(np.zeros(12000), 6.0, fs_hz=FS_HZ, half_window_s=H_seconds, band_hz=(5.0, 80.0), high_cutoff_hz=30.0)
assert abs(zero_features[0]) < 1e-12
assert abs(zero_features[1] - 8.298755186721992) < 1e-9
assert abs(zero_features[2]) < 1e-12
print(f"[window_check] H_s={H_seconds:.2f} h_samples={h_samples} window_length={2 * h_samples + 1} zero_features={[round(v, 6) for v in zero_features]}")"""
    code("teaching", check_cell)

    md("""### 2.2 Closed-form linear discriminant analysis

For two classes with means $\\mu_0,\\mu_1$ and pooled within-class covariance $\\mathbf{S}_W$ (Eq. (5)), Fisher's linear discriminant direction and threshold follow in closed form (Eqs. (6)–(7)) (Fisher, 1936).

$$\\mu_c = \\frac{1}{n_c}\\sum_{i:y_i=c} \\mathbf{x}_i, \\qquad \\mathbf{S}_W = \\frac{1}{n_0+n_1-2}\\sum_{c\\in\\{0,1\\}}\\sum_{i:y_i=c}(\\mathbf{x}_i-\\mu_c)(\\mathbf{x}_i-\\mu_c)^\\top.\\tag{5}$$

$$\\mathbf{w} = \\mathbf{S}_W^{-1}(\\mu_1-\\mu_0), \\qquad b = -\\mathbf{w}^\\top \\frac{\\mu_1+\\mu_0}{2}.\\tag{6}$$

$$\\hat{y} = \\mathbb{1}\\left[\\mathbf{w}^\\top \\mathbf{x}_w + b > 0\\right].\\tag{7}$$

The decision assumes Gaussian class-conditional features with equal covariance and requires $\\mathbf{S}_W$ to be invertible ($n_0+n_1-2 \\ge d$ and no collinear features). With $n_0+n_1=8$ training events and $d=3$, the covariance estimate has 6 degrees of freedom; no regularization is used, so this small-sample regime is a stated limitation.""")
    slice_block("fit_lda")
    slice_block("predict_lda")
    md("""Design notes: `fit_lda` validates that each class has at least two training samples, computes means and the pooled covariance with NumPy matrix products, and solves $\\mathbf{S}_W\\mathbf{w}=\\mu_1-\\mu_0$ with `np.linalg.solve`; `predict_lda` returns class 1 when the score exceeds zero. No random initialization or iterative optimization is involved, so the fit is deterministic on CPU.""")

    md(f"""### 2.3 Dataset assembly and evaluation protocol

`build_event_dataset` applies the one-to-one greedy matching rule of Volume 02 (Eq. (8)) within tolerance $\\mathrm{{tol}}={tolerance:.2f}$ s, extracts features at the **detected** time using the tier's denoised signal, and inherits the train/test split from the matched ground-truth event (event centre time < 6.0 s is train; ≥ 6.0 s is test). `evaluate_classification` fits LDA on the train split, predicts on the test split, and reports accuracy (Eq. (9)) together with the majority-class baseline accuracy $\\max(\\pi_0,\\pi_1)$ on the test labels and the 2×2 confusion matrix.

$$\\text{{accept pairs }} (i,j) \\text{{ in ascending order of }} |\\hat{{t}}_i - t_j| \\text{{ with }} |\\hat{{t}}_i - t_j| \\le \\mathrm{{tol}},\\ i,j\\text{{ unused}}.\\tag{{8}}$$

$$\\mathrm{{Acc}} = \\frac{{1}}{{n_{{\\text{{test}}}}}}\\sum_{{i=1}}^{{n_{{\\text{{test}}}}}} \\mathbb{{1}}\\left[\\hat{{y}}_i = y_i\\right].\\tag{{9}}$$

Assembling features from the denoised signal at detected (not ground-truth) times propagates upstream detection timing errors into the feature windows; on the chain excerpt the timing error is at most 0.016 s against a 0.12 s half-window, so the feature window still covers the burst.""")
    slice_block("match_detections")
    slice_block("build_event_dataset")
    slice_block("evaluate_classification")

    md("""### 2.4 Upstream denoising and detection slices

To remain independently runnable, this volume embeds verbatim the upstream functions used to reconstruct tier detections: `savgol_denoise` (research-execution values W=15, p=3 used by tiers T1 and T2; formalized in Volume 01 Eq. (5)) and the fixed/adaptive threshold detectors from Volume 02 (formalized in Volume 02 Eqs. (1)–(4)). The adaptive detector slice carries the same stale docstring documented in Volume 02 §2.3; the implementation computes the median plus `mad_k * 1.4826 * MAD`, as used throughout this volume, and the slice is preserved verbatim as an erratum rather than edited.

> **Implementation note (erratum, inherited from Volume 02 §2.3).** The docstring of `adaptive_threshold_detect` says the threshold is the envelope mean plus `mad_k` standard deviations; the code computes `median + mad_k * 1.4826 * MAD`. Code is authoritative.""")
    slice_block("savgol_denoise")
    slice_block("rms_envelope")
    slice_block("_peaks_above")
    slice_block("fixed_threshold_detect")
    slice_block("adaptive_threshold_detect")

    # ---------------- Section 3 ------------------------------------------
    md(f"""## 3 Experimental Setup

### 3.1 Data and provenance

The frozen synthetic record of Volumes 01 and 02 is reused unchanged: 12 s at 1 kHz (seed `{Sig['seed']}`), four low-frequency baseline tones, white Gaussian noise ({Sig['noise_sigma']:.2f} standard deviation), and 16 burst events (two classes, 8 train + 8 test; class A: 34 Hz carrier, 0.038 s envelope sigma, 1.45 amplitude; class B: 25 Hz, 0.085 s, 1.20, with seeded per-event jitter). Ground-truth event times, classes, and splits are embedded in the expectation payload; signals are the frozen `noisy`/`clean` arrays in a data-only npz (`allow_pickle=False`; npz SHA-256 `{frozen['npz_sha256']}`, noisy SHA-256 `{Sig['noisy_sha256']}`). Evidence tier: exploratory synthetic.

### 3.2 Evaluation protocol

- **Conditional task**: the headline result conditions on tier T2 detections matched one-to-one to ground truth within ±{tolerance:.2f} s. Unmatched false positives are excluded and missed events are absent; this is not an end-to-end detection-plus-classification measurement.
- **Split**: train events have ground-truth centre time < 6.0 s (8 events, 4 per class on T2); test events have centre time ≥ 6.0 s (8 events on T2; 7 matched events on T1 because the fixed threshold misses one test event). The split is inherited from the matched ground-truth event, not from the detected time.
- **Features and model**: research-execution feature half-window H=0.12 s (h=round(1000*0.12)=120 samples, 241-sample window), band 5–80 Hz, cutoff 30 Hz; closed-form two-class LDA with class A → 0 and class B → 1; no standardization, no regularization, no hyperparameter search.
- **Per-tier reporting**: tiers T0, T1, and T2 are evaluated separately with their own matched event sets and their own train-fit LDA model; accuracies are not pooled across tiers. T0 uses raw signal plus fixed-threshold detections, T1 uses research-execution Savitzky–Golay denoising plus fixed-threshold detections, and T2 uses the same denoised signal plus adaptive-threshold detections; only T2 matches the full research execution path.

### 3.3 Hyperparameters and configuration layers

**Table 3.1.** Five-layer labeling of classification-related parameters: function defaults, the library default execution path, the research execution path, controlled variants (including historical tiers), and diagnostic experiments. Note the two function defaults differ: `extract_event_features` defaults to half_window_s=0.10 s, while `build_event_dataset` defaults to half_window_s=0.12 s. The library default execution path is the ordinary user default; the research execution path is the configuration used by this volume's frozen results and replay (not a library default); historical tiers are conditional protocols.

| Layer | Parameters / configuration | Description | Evidence |
|---|---|---|---|
| Function default parameters | `extract_event_features`: half_window_s=0.10 s, band 5–80 Hz, cutoff 30 Hz; `build_event_dataset`: half_window_s=0.12 s, band 5–80 Hz, cutoff 30 Hz; `fit_lda` has no tuning parameters | direct calls without overrides; the extractor and dataset-constructor half-window defaults differ | `classify.py:10-11, 97-99` |
| Library default execution path (`LIBRARY_DEFAULT_CONFIG`) | classify half-window 0.10 s, band 5–80 Hz, cutoff 30 Hz; upstream denoise mode `moving_average` W=5; upstream detection mode `fixed`, threshold 0.9 | ordinary user default configuration | `config.py:28-50` |
| Research execution path (`RESEARCH_CONFIG`) | classify half-window 0.12 s, band 5–80 Hz, cutoff 30 Hz; upstream denoise `savgol` W=15, p=3; upstream detection mode `adaptive`, mad_k=1.5 | configuration used for all frozen results and recommended tier T2 | `config.py:52-74` |
| Controlled variants / historical tiers | T0: raw signal + fixed 0.9 detections, features computed from raw signal; T1: research SavGol denoised signal + fixed 0.9 detections; T2: research SavGol denoised signal + adaptive k=1.5 detections; each tier fits its own LDA on matched training events | T0 and T1 do not follow the research execution path (T0 is raw + fixed, T1 uses the fixed detector); only T2 matches it in full | `classify.py:53-94`; `config.py:83-122`; Section 5 |
| Diagnostic experiments | none in this volume; the chain-excerpt classification is a replay consistency check, not a hyperparameter diagnostic | — | Section 4.4 |
| Matching tolerance | 0.10 s in all layers | | `config.py:26` |

### 3.4 Environment, cross-platform, and Colab instructions

- **Dependency matrix (tested versions)**: Python 3.11.15; NumPy 2.2.6; SciPy 1.17.1; Matplotlib 3.11.2; nbformat 5.11.1; nbclient 0.11.0; ipykernel 7.4.0. Minimum requirements: Python ≥ 3.10, NumPy ≥ 1.26, SciPy ≥ 1.11, Matplotlib ≥ 3.8; no extra pip dependencies.
- **macOS**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; CPU default.
- **Windows**: `py -3.11 -m venv .venv`, activate, then `pip install numpy scipy matplotlib` (PyPI prebuilt CPU wheels; CUDA not required).
- **Linux**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; if CJK fonts are needed by the shared style helper, run `sudo apt-get install fonts-noto-cjk` (or install `fonts-wqy-microhei`).
- **Colab**: the first code cell is a guard that installs `fonts-noto-cjk` only when `google.colab` is present; no extra Python packages are required; runs stay offline.
- **Verification boundaries**: fully rebuilt and re-run on macOS (Python 3.11.15, CPU); Windows/Linux/Colab are guaranteed by static audit (`scripts/audit_notebook.py`, 0 hits), portable patterns, and the instructions above, not by on-device testing. CPU default with fixed data seed gives identical numbers when floating-point library versions match.""")

    # ---------------- Section 4 ------------------------------------------
    md(f"""## 4 Results

### 4.1 Feature behaviour on the matched T2 dataset

Table 4.1 summarizes the three features on the training split of the T2 matched dataset (4 events per class). Class means differ strongly in dominant frequency and high-band energy ratio, whereas peak amplitude overlaps considerably.

**Table 4.1.** Train-split feature summaries for tier T2 matched events (4 events per class; mean ± population standard deviation, ddof=0). Features are computed at detected event times from the T2 denoised signal with research-execution window H=0.12 s (h=120 samples, 241-sample window).

| Feature (units) | Class A (mean ± std) | Class B (mean ± std) |
|---|---|---|
{stat_row(0)}
{stat_row(1)}
{stat_row(2)}""")
    dataset_cell = """\
# Reconstruct the T2 pipeline on embedded data, build the matched dataset, and assert feature statistics.
tolerance = float(S["tolerance_s"])
half_window_s = 0.12
band_hz = (5.0, 80.0)
high_cutoff_hz = 30.0
signal_T1 = savgol_denoise(NOISY, window=15, polyorder=3)
signal_T2 = signal_T1
detected_T1 = fixed_threshold_detect(signal_T1, fs_hz=FS_HZ, threshold=0.9)
detected_T2, threshold_T2 = adaptive_threshold_detect(signal_T2, fs_hz=FS_HZ, mad_k=1.5)
dataset_T2 = build_event_dataset(signal_T2, EVENTS, detected_T2, tolerance_s=tolerance, fs_hz=FS_HZ, half_window_s=half_window_s, band_hz=band_hz, high_cutoff_hz=high_cutoff_hz)
frozen_t2 = EXPECTED["classify"]["tiers"]["T2"]
assert len(dataset_T2) == frozen_t2["train_count"] + frozen_t2["test_count"]
for cls_name, label_id in (("A", 0), ("B", 1)):
    rows = np.asarray([r["features"] for r in dataset_T2 if r["split"] == "train" and r["label"] == label_id], dtype=float)
    frozen_stats = EXPECTED["classify"]["train_feature_stats"][cls_name]
    assert len(rows) == frozen_stats["count"]
    assert_close_sequence(rows.mean(axis=0), frozen_stats["mean"], atol=1e-12, label=f"stats.{cls_name}.mean")
    assert_close_sequence(rows.std(axis=0), frozen_stats["std"], atol=1e-12, label=f"stats.{cls_name}.std")
    for idx, name in enumerate(EXPECTED["classify"]["feature_names"]):
        print(f"[feature_stats] class={cls_name} feature={name} mean={rows[:, idx].mean():.6f} std={rows[:, idx].std():.6f} n={len(rows)}")
train_count = sum(r["split"] == "train" for r in dataset_T2)
test_count = sum(r["split"] == "test" for r in dataset_T2)
print(f"[dataset] tier=T2 matched_events={len(dataset_T2)} train={train_count} test={test_count} threshold_T2={threshold_T2:.6f}")"""
    code("teaching", dataset_cell)
    md(f"""Table 4.1 shows why the three-feature linear model can separate the synthetic classes: dominant frequency differs by 8.3 Hz between class means (33.2 Hz vs 24.9 Hz) and the high-band energy ratio differs by 0.58 (0.65 vs 0.07), whereas peak amplitude means are nearly equal (1.82 vs 1.80 a.u.). In the fitted LDA direction, however, the two spectral features do not contribute equally: the signed mean-difference contributions w_j(μ_B,j − μ_A,j) are +{f6(contributions[0])} for peak amplitude, {f6(contributions[1])} for dominant frequency, and +{f6(contributions[2])} for high-band energy ratio. Separation is therefore driven mainly by the high-band energy ratio; because the dominant-frequency weight is positive while class B has lower dominant frequency, that feature contributes negatively. These summaries cover only 4 training events per class and are descriptive, not estimates of population parameters.""")

    md(rf"""### 4.2 Closed-form LDA fit and evaluation

Table 4.2 reports the fitted T2 model coefficients and evaluation metrics. Training accuracy is computed on the same 8 events used to fit the model; test accuracy is computed on the 8 matched test events. The majority-class baseline predicts the majority test label for every event.

**Table 4.2.** Fitted tier T2 closed-form LDA model and conditional evaluation results (train 8 events, test 8 events, tolerance ±{tolerance:.2f} s). Class A is label 0 and class B is label 1.

| Quantity | Value |
|---|---|
| $w_{{\text{{peak\_amplitude}}}}$ | {f6(lda['weights'][0])} |
| $w_{{\text{{dominant\_frequency\_hz}}}}$ | {f6(lda['weights'][1])} |
| $w_{{\text{{high\_band\_energy\_ratio}}}}$ | {f6(lda['weights'][2])} |
| Intercept $b$ | {f6(lda['intercept'])} |
| Train / test events | {headline['train_count']} / {headline['test_count']} |
| Train accuracy | {f6(headline['train_accuracy'])} |
| Test accuracy (headline) | {f6(headline['test_accuracy'])} |
| Majority-class test baseline | {f6(headline['majority_baseline_test_accuracy'])} |
| Confusion matrix (rows true A,B; cols pred A,B) | `{headline['confusion_matrix']}` |
| Signed contribution $w_j(\mu_{{B,j}}-\mu_{{A,j}})$: peak amplitude | {contributions[0]:+.6f} |
| Signed contribution $w_j(\mu_{{B,j}}-\mu_{{A,j}})$: dominant frequency (Hz) | {contributions[1]:+.6f} |
| Signed contribution $w_j(\mu_{{B,j}}-\mu_{{A,j}})$: high-band energy ratio | {contributions[2]:+.6f} |
| Sum of signed contributions $\mathbf{{w}}^\top(\mu_B-\mu_A)$ | {float(np.sum(contributions)):+.6f} |""")
    lda_cell = """\
# Fit and evaluate LDA on the T2 matched dataset; assert frozen model and metrics.
lda_weights, lda_intercept = fit_lda([r["features"] for r in dataset_T2 if r["split"] == "train"], [r["label"] for r in dataset_T2 if r["split"] == "train"])
evaluation_T2 = evaluate_classification(dataset_T2)
frozen_lda = EXPECTED["classify"]["lda_model"]
assert len(lda_weights) == len(frozen_lda["weights"]) == 3
assert_close_sequence(lda_weights, frozen_lda["weights"], atol=1e-9, label="lda.weights")
assert abs(float(lda_intercept) - frozen_lda["intercept"]) < 1e-9
assert len(evaluation_T2["weights"]) == len(frozen_lda["weights"]) == 3
assert_close_sequence(evaluation_T2["weights"], frozen_lda["weights"], atol=1e-9, label="lda.eval_weights")
assert evaluation_T2["train_count"] == EXPECTED["classify"]["tiers"]["T2"]["train_count"]
assert evaluation_T2["test_count"] == EXPECTED["classify"]["tiers"]["T2"]["test_count"]
assert abs(evaluation_T2["test_accuracy"] - EXPECTED["classify"]["tiers"]["T2"]["test_accuracy"]) < 1e-9
assert evaluation_T2["confusion_matrix"] == EXPECTED["classify"]["tiers"]["T2"]["confusion_matrix"]
for idx, name in enumerate(EXPECTED["classify"]["feature_names"]):
    print(f"[lda] weight feature={name} value={lda_weights[idx]:.6f}")
print(f"[lda] intercept={lda_intercept:.6f}")
train_A = np.asarray([r["features"] for r in dataset_T2 if r["split"] == "train" and r["label"] == 0], dtype=float)
train_B = np.asarray([r["features"] for r in dataset_T2 if r["split"] == "train" and r["label"] == 1], dtype=float)
mean_gap = train_B.mean(axis=0) - train_A.mean(axis=0)
contributions_T2 = lda_weights * mean_gap
assert contributions_T2[2] > 19.0 and contributions_T2[2] > abs(contributions_T2[1]) + abs(contributions_T2[0])
assert abs(float(np.sum(contributions_T2)) - 17.025333) < 1e-5
for name, w_val, gap_val, contrib in zip(EXPECTED["classify"]["feature_names"], lda_weights, mean_gap, contributions_T2, strict=True):
    print(f"[lda_contrib] feature={name} weight={w_val:.6f} mean_gap_B_minus_A={gap_val:.6f} contribution={contrib:+.6f}")
print(f"[lda_contrib] sum_signed_contributions={float(np.sum(contributions_T2)):.6f} dominant_feature=high_band_energy_ratio")
print(f"[classify] tier=T2 n_train={evaluation_T2['train_count']} n_test={evaluation_T2['test_count']} train_accuracy={evaluation_T2['train_accuracy']:.6f} test_accuracy={evaluation_T2['test_accuracy']:.6f} majority_baseline={evaluation_T2['majority_baseline_test_accuracy']:.6f} confusion={evaluation_T2['confusion_matrix']}")
print("[assert] classification_t2_matches_frozen=True")"""
    code("teaching", lda_cell)
    md(f"""The fitted T2 model has weights [{f6(lda['weights'][0])}, {f6(lda['weights'][1])}, {f6(lda['weights'][2])}] and intercept {f6(lda['intercept'])}. Because feature scales and class-mean gaps differ, the weights alone do not show which feature drives separation; the signed mean-difference contributions w_j(μ_B,j − μ_A,j) do: +{f6(contributions[0])} for peak amplitude, {f6(contributions[1])} for dominant frequency, and +{f6(contributions[2])} for high-band energy ratio, summing to {float(np.sum(contributions)):+.6f}. The positive dominant-frequency weight (0.311349) multiplies a negative class-mean gap (−8.298755 Hz), so lower dominant frequency pushes class B scores downward; the negative high-band-ratio weight (−33.740057) multiplies a large negative gap (−0.578190), producing the dominant positive contribution (+19.508168) that makes class B scores positive overall. Test accuracy is {f6(headline['test_accuracy'])} (8/8) against a majority baseline of {f6(headline['majority_baseline_test_accuracy'])}; all four test events of each class are correctly classified (`[[4, 0], [0, 4]]`). With 8 test events, a single error would change accuracy by 12.5 percentage points, so this value is an exploratory synthetic result rather than a precise performance estimate.""")

    md("""### 4.3 Feature-plane and decision-score behaviour

Figure 4.1 visualizes the matched T2 dataset and the fitted decision scores. The left panel shows the two spectral features with class-coded markers and filled (train) versus open (test) markers; the right panel shows the LDA decision score per event against event time, with the train/test boundary at 6.0 s and the zero decision threshold. No event is misclassified on the T2 test split, so the black × misclassification marker is absent.""")
    fig_code = """\
# Figure 4.1: feature plane (with zoom inset) and LDA decision scores for matched T2 events.
all_scores = np.asarray([float(np.dot(lda_weights, r["features"]) + lda_intercept) for r in dataset_T2])
all_pred = predict_lda([r["features"] for r in dataset_T2], lda_weights, lda_intercept)
test_mask = np.asarray([r["split"] == "test" for r in dataset_T2])
test_true = np.asarray([r["label"] for r in dataset_T2])[test_mask]
assert len(all_scores) == len(dataset_T2) == 16, "fig.all_scores_length"
assert len(all_pred) == len(dataset_T2) == 16, "fig.all_pred_length"
assert len(test_true) == int(np.sum(test_mask)) == 8, "fig.test_mask_length"
assert float(np.mean(all_pred[test_mask] == test_true)) == evaluation_T2["test_accuracy"]
from matplotlib.patches import Rectangle
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8))
styles = {"A": (SEMANTIC_COLORS["class_a"], "o"), "B": (SEMANTIC_COLORS["class_b"], "s")}
ax = axes[0]
for cls_name, (color, marker) in styles.items():
    for split in ("train", "test"):
        rows = [r for r in dataset_T2 if r["cls"] == cls_name and r["split"] == split]
        xs = [r["features"][1] for r in rows]
        ys = [r["features"][2] for r in rows]
        if split == "train":
            ax.scatter(xs, ys, c=color, marker=marker, s=58, edgecolors="#000000", linewidths=0.6, label=f"{cls_name} {split}", zorder=3)
        else:
            ax.scatter(xs, ys, facecolors="none", edgecolors=color, marker=marker, s=72, linewidths=1.9, label=f"{cls_name} {split}", zorder=3)
misclassified = [(r, score) for r, score, pred in zip(dataset_T2, all_scores, all_pred, strict=True) if pred != r["label"]]
if misclassified:
    ax.scatter([r["features"][1] for r, _ in misclassified], [r["features"][2] for r, _ in misclassified], marker="x", s=80, color=SEMANTIC_COLORS["misclassified"], linewidths=1.8, label="Misclassified", zorder=4)
zoom_x0, zoom_x1 = 28.55, 29.55
zoom_y0, zoom_y1 = 0.432, 0.449
ax.add_patch(Rectangle((zoom_x0, zoom_y0), zoom_x1 - zoom_x0, zoom_y1 - zoom_y0, fill=False, edgecolor="#555555", linewidth=0.9, zorder=2))
ax_ins = ax.inset_axes([0.20, 0.50, 0.32, 0.31])
inset_label_checks = []
for split, filled in (("train", True), ("test", False)):
    sub = [r for r in dataset_T2 if r["cls"] == "A" and r["split"] == split and zoom_x0 <= r["features"][1] <= zoom_x1 and zoom_y0 <= r["features"][2] <= zoom_y1]
    assert len(sub) == 1, (split, sub)
    x_val = sub[0]["features"][1]
    y_val = sub[0]["features"][2]
    if filled:
        marker_size = 70
        marker_lw = 0.7
        ax_ins.scatter([x_val], [y_val], c=SEMANTIC_COLORS["class_a"], marker="o", s=marker_size, edgecolors="#000000", linewidths=marker_lw, zorder=3)
    else:
        marker_size = 85
        marker_lw = 2.0
        ax_ins.scatter([x_val], [y_val], facecolors="none", edgecolors=SEMANTIC_COLORS["class_a"], marker="o", s=marker_size, linewidths=marker_lw, zorder=3)
    ann = ax_ins.annotate(split, (x_val, y_val), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
    inset_label_checks.append((split, x_val, y_val, marker_size, marker_lw, ann))
ax_ins.set_xlim(zoom_x0, zoom_x1 + 0.22)
ax_ins.set_ylim(zoom_y0, zoom_y1)
ax_ins.tick_params(labelsize=8)
ax_ins.set_title("Zoom: class A pair", fontsize=8.5, pad=2)
finish_ax(ax_ins, grid_axis="both")
ax.set_xlabel("Dominant frequency (Hz)")
ax.set_ylabel("High-band energy ratio")
ax.set_xlim(18.5, 38.5)
ax.set_ylim(-0.06, 1.05)
ax.text(0.015, 0.97, "(a) Feature plane", transform=ax.transAxes, va="top", ha="left", fontsize=10)
finish_ax(ax, grid_axis="both")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=4, frameon=False, fontsize=8.0, columnspacing=0.7, handletextpad=0.3)
ax = axes[1]
score_low = min(all_scores) - 3.0
score_high = max(all_scores) + 6.0
ax.axvspan(0.0, S["train_end_s"], color="#EEEEEE", zorder=0)
ax.axvline(S["train_end_s"], color=SEMANTIC_COLORS["truth"], linestyle="--", linewidth=1.0)
ax.axhline(0.0, color=SEMANTIC_COLORS["truth"], linestyle=":", linewidth=1.0)
ax.text(0.22, 0.9, "score = 0", fontsize=8)
for cls_name, (color, marker) in styles.items():
    rows = [(r, sc) for r, sc in zip(dataset_T2, all_scores, strict=True) if r["cls"] == cls_name]
    for split in ("train", "test"):
        sub = [(r, sc) for r, sc in rows if r["split"] == split]
        xs = [r["time_s"] for r, _ in sub]
        ys = [sc for _, sc in sub]
        if split == "train":
            ax.scatter(xs, ys, c=color, marker=marker, s=52, edgecolors="#000000", linewidths=0.6, label=f"{cls_name} {split}", zorder=3)
        else:
            ax.scatter(xs, ys, facecolors="none", edgecolors=color, marker=marker, s=66, linewidths=1.7, label=f"{cls_name} {split}", zorder=3)
if misclassified:
    ax.scatter([r["time_s"] for r, _ in misclassified], [sc for _, sc in misclassified], marker="x", s=80, color=SEMANTIC_COLORS["misclassified"], linewidths=1.8, label="Misclassified", zorder=4)
ax.set_xlabel("Event time (s)")
ax.set_ylabel("LDA decision score")
ax.set_xlim(0.0, S["duration_s"])
ax.set_ylim(score_low, score_high)
ax.text(0.015, 0.97, "(b) Decision score", transform=ax.transAxes, va="top", ha="left", fontsize=10)
finish_ax(ax, grid_axis="both")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=4, frameon=False, fontsize=8.0, columnspacing=0.7, handletextpad=0.3)
assert_no_glyph_warnings(fig)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
left_ax_bb = axes[0].get_window_extent(renderer)
inset_tick_boxes = [t.get_window_extent(renderer) for t in ax_ins.get_yticklabels() if t.get_text()]
assert inset_tick_boxes
inset_clearance = min(b.x0 for b in inset_tick_boxes) - left_ax_bb.x0
assert inset_clearance > 8.0, inset_clearance
inset_label_clearances = []
for _split, _x_val, _y_val, _msize, _mlw, _ann in inset_label_checks:
    _ann_bb = _ann.get_window_extent(renderer)
    _cx, _cy = ax_ins.transData.transform((_x_val, _y_val))
    _marker_radius_px = (0.5 * np.sqrt(_msize) + 0.5 * _mlw) * fig.dpi / 72.0
    _clr = _ann_bb.x0 - (_cx + _marker_radius_px)
    assert _clr > 0.5, ("inset label overlaps marker", _split, _clr, _ann_bb.x0, _cx, _marker_radius_px)
    inset_label_clearances.append((_split, _clr))
print(f"[fig_boundary] fig4_1_inset_y_tick_clearance_px={inset_clearance:.1f} inset_label_min_clearance_px={min(c for _, c in inset_label_clearances):.1f}")
show_fig(fig)"""
    code("teaching", fig_code)
    md("""**Figure 4.1.** Feature-plane and decision-score behaviour of the T2 matched dataset (16 events). Panel (a): dominant frequency (Hz) versus high-band energy ratio; class A events use vermillion circles and class B events sky-blue squares; filled markers are train events (8) and open markers are test events (8). The inset zooms the overlapping class A train/test pair at 29.045643 Hz (high-band ratio 0.442267 for train vs 0.438835 for test), separating markers that overlap on the main axes. Panel (b): LDA decision score per event versus event time; the light gray span marks the train interval (< 6.0 s), the dashed vertical line marks the 6.0 s boundary, and the dotted horizontal line marks score 0; class scores are negative for A and positive for B, and no event is misclassified (no × marker appears). Reading: a single linear boundary separates the synthetic classes on both splits, with the high-band energy ratio dominating the signed LDA separation.""")
    md("""Both panels show perfect separation on the matched T2 dataset: class A events cluster near 33 Hz dominant frequency with high-band ratio around 0.65 and negative scores near −6.6, while class B events cluster near 25 Hz with ratio around 0.07 and positive scores near +8.2; the inset resolves the overlapping class A train/test pair at 29.045643 Hz (0.442267 vs 0.438835). The positive score gap of class B reflects the signed mean-difference contributions reported in Section 4.2 (dominant feature: high-band energy ratio, +19.508168), and the large separation relative to within-class scatter reflects the synthetic class design rather than a challenging real-world classification problem.""")

    md(f"""### 4.4 Chain-excerpt event classification

Table 4.3 reports the two events inside the [7.0, 9.0) s chain excerpt. Features are extracted from the window-local denoised signal at the chain detections (7.334 s and 8.264 s, using the archived full-record T2 threshold from Volume 02) with the cached T2 LDA weights and intercept; features match the headline T2 dataset within 1e-12 and predicted labels match exactly, as asserted by the chain cell below.

**Table 4.3.** Chain-excerpt event classification ([7.0, 9.0) s). Features are `[peak_amplitude, dominant_frequency_hz, high_band_energy_ratio]`; score is $\\mathbf{{w}}^\\top\\mathbf{{x}}_w + b$; positive scores predict class B (label 1), non-positive scores predict class A (label 0).

| Truth time (s) | Detected time (s) | Truth class | Features | Score | Predicted class |
|---|---|---|---|---|---|
{chain_table_rows}""")
    chain_cell = """\
# Chain-excerpt classification: window-local denoise + archived T2 threshold + cached T2 LDA;
# prints the standardized CHAIN 03 line.
cw = EXPECTED["chain_window"]
assert isinstance(cw["i0"], int) and isinstance(cw["i1"], int)
assert float(cw["start_s"]) == 7.0 and float(cw["end_s"]) == 9.0
assert cw["i0"] == 7000 and cw["i1"] == 9000 and cw["n_samples"] == 2000
assert cw["n_samples"] == cw["i1"] - cw["i0"]
assert cw["i0"] == int(round(float(cw["start_s"]) * FS_HZ))
assert cw["i1"] == int(round(float(cw["end_s"]) * FS_HZ))
assert (float(cw["end_s"]) - float(cw["start_s"])) * FS_HZ == float(cw["n_samples"])
chain_detect = EXPECTED["chain_detect"]
chain_expected = EXPECTED["chain_classify"]
i0, i1 = cw["i0"], cw["i1"]
raw_w = NOISY[i0:i1]
den_w = savgol_denoise(raw_w, window=15, polyorder=3)
env_w = rms_envelope(den_w, fs_hz=FS_HZ, smooth_s=0.05)
archived_threshold = EXPECTED["detect_tiers"]["T2"]["threshold"]
chain_times = _peaks_above(env_w, archived_threshold, FS_HZ, 0.25) + cw["start_s"]
assert len(chain_times) == len(chain_detect["detected_s"]) == 2
assert_close_sequence(chain_times, chain_detect["detected_s"], atol=1e-12, label="chain.detected_s")
window_events = [e for e in EVENTS if cw["start_s"] <= e["time_s"] < cw["end_s"]]
truth_w = [e["time_s"] for e in window_events]
assert len(chain_detect["truth_s"]) == len(truth_w) == 2
assert_close_sequence(chain_detect["truth_s"], truth_w, atol=1e-12, label="chain.truth_s")
match_w = match_detections(chain_times, truth_w, tolerance)
pair_errors = {int(i): float(err) for i, j, err in match_w["pairs"]}
assert set(pair_errors) == set(range(len(chain_times)))
live_errors = [pair_errors[i] for i in range(len(chain_times))]
assert len(chain_detect["errors_s"]) == len(live_errors) == 2
assert_close_sequence(chain_detect["errors_s"], live_errors, atol=1e-9, label="chain.errors_s")
weights_T2 = EXPECTED["classify"]["lda_model"]["weights"]
intercept_T2 = EXPECTED["classify"]["lda_model"]["intercept"]
assert len(chain_expected["lda_weights"]) == len(weights_T2) == 3, "chain.lda_weights_length"
assert_close_sequence(chain_expected["lda_weights"], weights_T2, atol=1e-12, label="chain.lda_weights_copy")
assert abs(float(chain_expected["lda_intercept"]) - float(intercept_T2)) < 1e-12, "chain.lda_intercept_copy"
assert len(lda_weights) == len(weights_T2) == 3
assert_close_sequence(lda_weights, weights_T2, atol=1e-9, label="chain.lda_weights")
assert abs(float(lda_intercept) - intercept_T2) < 1e-9
chain_rows = []
for det_index in sorted(range(len(chain_times)), key=lambda k: chain_times[k]):
    truth_local = None
    for i, j, err in match_w["pairs"]:
        if i == det_index:
            truth_local = j
    assert truth_local is not None
    event = window_events[truth_local]
    feats = extract_event_features(den_w, float(chain_times[det_index]) - cw["start_s"], fs_hz=FS_HZ, half_window_s=half_window_s, band_hz=band_hz, high_cutoff_hz=high_cutoff_hz)
    score = float(np.dot(np.asarray(weights_T2, dtype=float), np.asarray(feats, dtype=float)) + intercept_T2)
    pred = int(predict_lda([feats], weights_T2, intercept_T2)[0])
    chain_rows.append({"time_s": float(chain_times[det_index]), "truth_time_s": float(event["time_s"]), "truth_cls": event["cls"], "pred_cls": "A" if pred == 0 else "B", "features": [float(v) for v in feats], "score": score, "pred_label": pred})
assert len(chain_rows) == len(chain_expected["events"]) == 2
assert_same_shape(chain_rows, chain_expected["events"], "chain.events")
for got, expected in zip(chain_rows, chain_expected["events"], strict=True):
    assert abs(got["time_s"] - expected["time_s"]) < 1e-12
    assert abs(got["truth_time_s"] - expected["truth_time_s"]) < 1e-12
    assert got["truth_cls"] == expected["truth_cls"]
    assert got["pred_cls"] == expected["pred_cls"]
    assert abs(got["score"] - expected["score"]) < 1e-9
    assert len(got["features"]) == len(expected["features"]) == 3, "chain.event.features_length"
    assert_close_sequence(got["features"], expected["features"], atol=1e-12, label="chain.event.features")
    full_row = [r for r in dataset_T2 if r["truth_index"] == expected["truth_index"]]
    assert len(full_row) == 1
    assert_close_sequence(got["features"], full_row[0]["features"], atol=1e-12, label="chain.features.t2")
live_scores = [row["score"] for row in chain_rows]
live_features = [row["features"] for row in chain_rows]
live_times = [row["time_s"] for row in chain_rows]
assert (chain_expected["n_events"] == len(chain_rows)
        == len(chain_expected["times_s"])
        == len(chain_expected["features"])
        == len(chain_expected["scores"])
        == len(chain_expected["true_labels"])
        == len(chain_expected["pred_labels"]) == 2), "chain.count_length_mismatch"
assert len(chain_expected["scores"]) == len(live_scores) == 2
assert_close_sequence(chain_expected["scores"], live_scores, atol=1e-9, label="chain.scores")
assert len(chain_expected["features"]) == len(live_features) == 2
assert_same_shape(chain_expected["features"], live_features, "chain.features")
for exp_row, got_row in zip(chain_expected["features"], live_features, strict=True):
    assert len(exp_row) == len(got_row) == 3, "chain.features.row_length"
    assert_close_sequence(exp_row, got_row, atol=1e-12, label="chain.features.row")
assert_close_sequence(chain_expected["times_s"], live_times, atol=1e-12, label="chain.times_s")
truth_labels = [row["truth_cls"] for row in chain_rows]
pred_labels = [row["pred_cls"] for row in chain_rows]
assert_equal_sequence(list(chain_expected["true_labels"]), truth_labels, "chain.true_labels")
assert_equal_sequence(list(chain_expected["pred_labels"]), pred_labels, "chain.pred_labels")
accuracy = sum(row["pred_label"] == (0 if row["truth_cls"] == "A" else 1) for row in chain_rows) / len(chain_rows)
assert abs(accuracy - chain_expected["accuracy"]) < 1e-9
for row in chain_rows:
    print(f"[chain_event] truth_time_s={row['truth_time_s']:.2f} detected_time_s={row['time_s']:.3f} truth_cls={row['truth_cls']} score={row['score']:.6f} pred_cls={row['pred_cls']} features={[round(v, 6) for v in row['features']]}")
print(f"[frozen_check] chain_classify_matches_frozen=True features_match_t2_dataset=True")
print(f"CHAIN 03 classify: window=[{cw['start_s']:.1f},{cw['end_s']:.1f})s n_events={len(chain_rows)} times_s=[{chain_rows[0]['time_s']:.6f}, {chain_rows[1]['time_s']:.6f}] true_labels={truth_labels} pred_labels={pred_labels} accuracy={accuracy:.6f}")"""
    code("teaching", chain_cell)
    md(f"""The chain example confirms that the window-local denoised features at the two detected times equal the corresponding full-record T2 dataset features within `1e-12`, and that predictions match truth: event {chain_classify['events'][0]['truth_cls']} at {chain_classify['events'][0]['time_s']:.3f} s scores {f6(chain_classify['events'][0]['score'])} and is predicted as {chain_classify['events'][0]['pred_cls']}; event {chain_classify['events'][1]['truth_cls']} at {chain_classify['events'][1]['time_s']:.3f} s scores {f6(chain_classify['events'][1]['score'])} and is predicted as {chain_classify['events'][1]['pred_cls']}. The two-event chain accuracy is {f6(chain_classify['accuracy'])}; this is a consistency check on a two-event excerpt, not a performance estimate, and it is not merged with the headline 8-event test accuracy.""")

    # ---------------- Section 5 ------------------------------------------
    md(f"""## 5 Ablation and Historical Evolution

### 5.1 Per-tier conditional classification

Historical tiers change the upstream detection input set while the feature extractor, feature configuration, and classifier remain fixed. Table 5.1 reports each tier's matched counts and conditional accuracy with its own train-fit LDA model. The three rows are separate conditional protocols on different matched subsets: T0 excludes 3 unmatched false positives; T1's fixed threshold misses one test event, so its test set has 7 events; T2 matches all 16 events.

**Table 5.1.** Per-tier conditional classification on matched detections (research-execution classify configuration; tolerance ±{tolerance:.2f} s). Features come from each tier's own input signal: raw signal for T0, research SavGol denoised signal for T1 and T2. Upstream detection counts are `n_detected / TP / FP / FN`. Bold marks the best value per metric column (train accuracy, test accuracy, majority baseline; higher is better; ties bolded). Rows are separate protocols and are never pooled.

| Tier | Upstream detection | $n_{{\\text{{train}}}}$ | $n_{{\\text{{test}}}}$ | Train acc. | Test acc. | Majority baseline | Note |
|---|---|---|---|---|---|---|---|
{tier_classify_row('T0')}
{tier_classify_row('T1')}
{tier_classify_row('T2')}""")
    tier_classify_cell = """\
# Recompute per-tier conditional classification and assert frozen counts/accuracies/weights.
signal_T0 = NOISY
tier_inputs = {
    "T0": (signal_T0, fixed_threshold_detect(signal_T0, fs_hz=FS_HZ, threshold=0.9)),
    "T1": (signal_T1, detected_T1),
    "T2": (signal_T2, detected_T2),
}
_truth_all = [e["time_s"] for e in EVENTS]
for tier in ("T0", "T1", "T2"):
    sig, det_times = tier_inputs[tier]
    _m = match_detections(det_times, _truth_all, tolerance)
    _tp, _fp, _fn = _m["tp"], _m["fp"], _m["fn"]
    _p = _tp / (_tp + _fp) if (_tp + _fp) > 0 else 0.0
    _r = _tp / (_tp + _fn) if (_tp + _fn) > 0 else 0.0
    _f1 = (2.0 * _p * _r / (_p + _r)) if (_p + _r) > 0 else 0.0
    det_info = {"pairs": _m["pairs"], "tp": _tp, "fp": _fp, "fn": _fn,
                "n_detected": int(len(det_times)),
                "n_truth": int(len(_truth_all)),
                "precision": float(_p), "recall": float(_r), "f1": float(_f1)}
    frozen_d = EXPECTED["detect_tiers"][tier]
    assert len(det_times) == len(frozen_d["detected_s"]) == frozen_d["detection"]["n_detected"] == det_info["n_detected"], (tier, "detect.length_count")
    assert_close_sequence(frozen_d["detected_s"], det_times, atol=1e-12, label=f"tier.{tier}.detected_s")
    for _key in ("tp", "fp", "fn", "n_detected", "n_truth"):
        assert det_info[_key] == frozen_d["detection"][_key], (tier, "detect", _key)
    for _key in ("precision", "recall", "f1"):
        assert abs(float(det_info[_key]) - float(frozen_d["detection"][_key])) < 1e-9, (tier, "detect", _key)
    dataset = build_event_dataset(sig, EVENTS, det_times, tolerance_s=tolerance, fs_hz=FS_HZ, half_window_s=half_window_s, band_hz=band_hz, high_cutoff_hz=high_cutoff_hz)
    result = evaluate_classification(dataset)
    frozen_t = EXPECTED["classify"]["tiers"][tier]
    assert result["train_count"] == frozen_t["train_count"], tier
    assert result["test_count"] == frozen_t["test_count"], tier
    assert result["confusion_matrix"] == frozen_t["confusion_matrix"], tier
    assert abs(result["train_accuracy"] - frozen_t["train_accuracy"]) < 1e-9, tier
    assert abs(result["test_accuracy"] - frozen_t["test_accuracy"]) < 1e-9, tier
    assert abs(result["majority_baseline_test_accuracy"] - frozen_t["majority_baseline_test_accuracy"]) < 1e-9, tier
    assert len(result["weights"]) == len(frozen_t["weights"]) == 3, tier
    assert_close_sequence(result["weights"], frozen_t["weights"], atol=1e-9, label=f"tier.{tier}.weights")
    assert abs(float(result["intercept"]) - frozen_t["intercept"]) < 1e-9, tier
    print(f"[tier_classify] tier={tier} n_train={result['train_count']} n_test={result['test_count']} train_accuracy={result['train_accuracy']:.6f} test_accuracy={result['test_accuracy']:.6f} majority_baseline={result['majority_baseline_test_accuracy']:.6f} confusion={result['confusion_matrix']}")
assert EXPECTED["classify"]["tiers"]["T1"]["weights"] == EXPECTED["classify"]["tiers"]["T2"]["weights"]
assert EXPECTED["classify"]["tiers"]["T1"]["intercept"] == EXPECTED["classify"]["tiers"]["T2"]["intercept"]
assert EXPECTED["classify"]["tiers"]["T0"]["weights"] != EXPECTED["classify"]["tiers"]["T2"]["weights"]
def _train_centres(sig, det_times):
    ds = build_event_dataset(sig, EVENTS, det_times, tolerance_s=tolerance, fs_hz=FS_HZ, half_window_s=half_window_s, band_hz=band_hz, high_cutoff_hz=high_cutoff_hz)
    return {r["truth_index"]: r["time_s"] for r in ds if r["split"] == "train"}
train_T0 = _train_centres(signal_T0, fixed_threshold_detect(signal_T0, fs_hz=FS_HZ, threshold=0.9))
train_T1 = _train_centres(signal_T1, detected_T1)
train_T2 = _train_centres(signal_T2, detected_T2)
assert train_T1 == train_T2
assert sorted(train_T0) == sorted(train_T2) and len(train_T2) == 8
shifted_train = [k for k in train_T2 if abs(train_T0[k] - train_T2[k]) > 1e-9]
max_shift = max(abs(train_T0[k] - train_T2[k]) for k in train_T2)
assert len(shifted_train) == 7 and abs(max_shift - 0.06) < 1e-9
print(f"[tier_shifts] train_events_shifted_T0_vs_T2={len(shifted_train)}/8 max_abs_centre_shift_s={max_shift:.6f} T1_T2_train_centres_equal=True")
print("[tier_classify] T1_T2_weights_and_intercept_equal=True T0_weights_differ=True")
print("[frozen_check] table_5_1_matches_frozen=True separate_conditional_protocols=True")"""
    code("teaching", tier_classify_cell)
    md(f"""Table 5.1 shows that all three conditional protocols reach accuracy {f6(cls_tiers['T0']['test_accuracy'])} on their own matched test sets, but the input sets are not the same: T0 classifies 8 matched test events while dropping 3 unmatched false positives; T1 classifies only 7 test events because its fixed threshold misses one event; T2 classifies 8 matched test events with no detection errors. The T1 test accuracy therefore comes from a different subset (one test event absent), and the equal accuracy values must not be read as a single pooled classification score. The T2 model is the headline configuration; T1 and T2 share identical denoised features and identical training detection centres for the matched training events, so they fit identical weights ({f6(cls_tiers['T2']['weights'][0])}, {f6(cls_tiers['T2']['weights'][1])}, {f6(cls_tiers['T2']['weights'][2])}) and intercept ({f6(cls_tiers['T2']['intercept'])}). T0's fitted weights differ from T1/T2, but two upstream factors change together between T0 and T2: (i) features are extracted from the raw signal for T0 rather than from the denoised signal, and (ii) 7 of 8 training detection centre times shift (maximum shift 0.06 s; for example, the event at 5.40 s is detected at 5.410 s under T0 versus 5.350 s under T2). The present experiment does not isolate these two effects; a controlled counterfactual holding either the feature signal or the detection centres fixed would be needed to attribute the weight difference to one factor alone.""")

    # ---------------- Section 6, 7, refs, appendix ------------------------
    md(f"""## 6 Discussion and Limitations

1. **Small sample and separable synthetic classes**: the dataset contains 8 training and 8 test events (7 matched test events for T1), all from one seed (`{Sig['seed']}`) of a synthetic generator whose class carriers (34 Hz vs 25 Hz) and envelope widths are designed to be distinguishable. Accuracy {f6(headline['test_accuracy'])} on 8 test events has coarse granularity (one error = 12.5 percentage points), and no confidence interval or cross-validation is reported. The evidence tier is exploratory synthetic, not headline-grade.
2. **Conditional task**: accuracy is computed only on matched detections within ±{tolerance:.2f} s. Unmatched false positives are excluded and missed events are absent; T1's result in particular conditions on a 7-event test subset because one event is missed upstream. No end-to-end detection-plus-classification accuracy is reported, and per-tier rows are not pooled.
3. **Model assumptions and estimation**: closed-form LDA assumes Gaussian class-conditional features with equal covariance and requires an invertible pooled covariance. With 8 training events and 3 features (6 degrees of freedom), the pooled covariance estimate is noisy; no shrinkage or regularization is applied. If a class had fewer than two matched training events, `fit_lda` would raise; this does not occur on the frozen record. LDA weights must be read through signed mean-difference contributions w_j(μ_B,j − μ_A,j); the positive dominant-frequency weight actually reduces class B scores because class B has lower dominant frequency, while the high-band energy ratio provides the dominant positive separation term.
4. **Feature and protocol choices**: the research execution path uses feature half-window H=0.12 s (h=120 samples, 241-sample window), the library default path uses 0.10 s, and the function signatures differ—`extract_event_features` defaults to 0.10 s while `build_event_dataset` defaults to 0.12 s; the 0.10 s variant is not evaluated here. Features are computed at detected times from the tier's input signal, so upstream timing errors and denoising attenuation propagate into the features; on the chain excerpt the timing errors are 0.016 s and 0.014 s (for 7.334 → 7.35 s and 8.264 → 8.25 s). T0's weight difference from T1/T2 conflates raw-signal features with 7/8 shifted training detection centres (maximum 0.06 s) and is not isolated by a counterfactual in this volume. The amplitude feature is weakly discriminative, while the high-band energy ratio dominates the fitted direction.
5. **Stale upstream docstring**: `adaptive_threshold_detect` (embedded verbatim for standalone reproduction) retains its stale mean/standard-deviation docstring; the erratum is stated in Section 2.4 and in Volume 02 §2.3. Code is authoritative throughout.""",
    )

    md(f"""## 7 Conclusion

On the frozen synthetic record, three windowed features separate the two burst classes after research-execution Savitzky–Golay denoising and adaptive-threshold detection: on the tier T2 matched set (8 training and 8 test events), closed-form LDA with weights [{f6(lda['weights'][0])}, {f6(lda['weights'][1])}, {f6(lda['weights'][2])}] and intercept {f6(lda['intercept'])} achieves test accuracy {f6(headline['test_accuracy'])} against a majority baseline of {f6(headline['majority_baseline_test_accuracy'])}. Signed mean-difference contributions show that separation is driven mainly by the high-band energy ratio (+{f6(contributions[2])}), while the dominant-frequency term contributes negatively ({f6(contributions[1])}) despite its positive weight because class B has lower dominant frequency. Chain-excerpt features match the headline T2 dataset within 1e-12 (labels match exactly), and per-tier protocols reach accuracy {f6(cls_tiers['T0']['test_accuracy'])}, {f6(cls_tiers['T1']['test_accuracy'])}, and {f6(cls_tiers['T2']['test_accuracy'])} on different matched subsets (n=8, 7, 8) that are reported separately. Future work includes evaluating on harder class overlaps, adding regularization or shrinkage for small training sets, reporting cross-validated uncertainty, and scoring detection and classification jointly end to end.""",
    )

    refs = """\
1. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188. DOI: [10.1111/j.1469-1809.1936.tb02137.x](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x).
2. Savitzky, A., & Golay, M. J. E. (1964). Smoothing and Differentiation of Data by Simplified Least Squares Procedures. *Analytical Chemistry*, 36(8), 1627–1639. DOI: [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047).
3. Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. DOI: [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
4. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. DOI: [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)."""
    md(f"## References\n\nAll references were verified against Crossref DOI records on 2026-12-19 for title, venue, volume/issue, pages, and year.\n\n{refs}")
    prov_table = slice_provenance_rows(list(slices.values()))
    md(f"""## Appendix: Reproducibility

- **Environment and seed**: fixed data seed `{Sig['seed']}`; verification environment Python 3.11.15, NumPy 2.2.6, SciPy 1.17.1, Matplotlib 3.11.2 (CPU default path). Frozen inputs and payloads are strictly hash-checked; recomputed results are asserted with numerical tolerances.
- **Embedded payload hashes**: frozen expectation payload SHA-256 `{payload_sha}`; frozen signal npz SHA-256 `{frozen['npz_sha256']}`; `noisy` array `{Sig['noisy_sha256']}`; `clean` array `{Sig['clean_sha256']}`.
- **Slice ↔ repository mapping** (extracted by AST at build time and verified verbatim; the stale docstring in `adaptive_threshold_detect` is intentionally preserved):

**Table A.1.** Source-slice-to-repository mapping (file, function, line range, slice source SHA-256 prefix, and repository file SHA-256 prefix).

{prov_table}

- **Build and verification**: generated by `examples/builders/build_03_classify.py`; automated build-time and runtime assertions recompute the T2 pipeline, feature statistics, signed LDA contributions, confusion matrices, per-tier conditional protocols, training-centre shifts, and chain-excerpt predictions from embedded data and frozen expectations; `CHAIN 03` is checked against Volumes 00 and 02 by `examples/check_chain.py`. Figures were inspected manually, references were verified manually against Crossref DOI records, and the independent Phase 5 review record is summarized in `examples/README.md`.
- **Verification boundaries**: full rebuild and re-run were performed on macOS (CPU); Windows/Linux/Colab are covered by a static audit with 0 hits, portable patterns, and the install instructions of Section 3.4, not by on-device testing.""")
    code("env", """\
# Deterministic environment and payload hash report.
import platform
import scipy
import matplotlib
print(f"[env] python={platform.python_version()} numpy={np.__version__} scipy={scipy.__version__} matplotlib={matplotlib.__version__} platform={platform.system()}")
print(f"[hashes] payload_sha256={PAYLOAD_SHA256} signal_npz_sha256={_SIGNAL_NPZ_SHA256} noisy_sha256={NOISY_SHA256} clean_sha256={CLEAN_SHA256}")""")

    cells = [md_cell(text) if kind == "md" else code_cell(text, role, hidden=hidden)
             for kind, role, text, hidden in specs]

    table_reg = VerifiedValueRegistry(
        ["Table 4.1", "Table 4.2", "Table 4.3", "Table 5.1"])
    table_reg.bind_header("Table 4.1", [
        "Feature (units)", "Class A (mean ± std)", "Class B (mean ± std)",
    ])
    table_reg.bind_header("Table 4.2", ["Quantity", "Value"])
    table_reg.bind_header("Table 4.3", [
        "Truth time (s)", "Detected time (s)", "Truth class", "Features",
        "Score", "Predicted class",
    ])
    table_reg.bind_header("Table 5.1", [
        "Tier", "Upstream detection", r"$n_{\text{train}}$",
        r"$n_{\text{test}}$", "Train acc.", "Test acc.",
        "Majority baseline", "Note",
    ])
    _exp_stats = expected_snapshot["stats_live"]
    _exp_lda = expected_snapshot["lda_t2_live"]
    _exp_cls = expected_snapshot["classify_live"]
    _exp_det = expected_snapshot["detection_metrics_live"]
    _exp_contrib = expected_snapshot["contributions"]
    _exp_chain_rows = expected_snapshot["chain_rows"]
    _fnames = ["peak_amplitude", "dominant_frequency_hz", "high_band_energy_ratio"]
    _units = ["a.u.", "Hz", "dimensionless"]
    _t41_keys = ["peakamplitudeau", "dominantfrequencyhzhz",
                 "highbandenergyratiodimensionless"]
    for _idx in range(3):
        table_reg.bind_row("Table 4.1", _t41_keys[_idx], [
            None,
            [_exp_stats["A"]["mean"][_idx], _exp_stats["A"]["std"][_idx]],
            [_exp_stats["B"]["mean"][_idx], _exp_stats["B"]["std"][_idx]],
        ])
    _t2_live = _exp_cls["T2"]
    _w_live = _exp_lda["weights"]
    table_reg.bind_row("Table 4.2", "wtextpeakamplitude", [None, _w_live[0]])
    table_reg.bind_row("Table 4.2", "wtextdominantfrequencyhz", [None, _w_live[1]])
    table_reg.bind_row("Table 4.2", "wtexthighbandenergyratio", [None, _w_live[2]])
    table_reg.bind_row("Table 4.2", "interceptb", [None, _exp_lda["intercept"]])
    table_reg.bind_row("Table 4.2", "traintestevents",
                       [None, [_t2_live["train_count"], _t2_live["test_count"]]])
    table_reg.bind_row("Table 4.2", "trainaccuracy",
                       [None, _t2_live["train_accuracy"]],
                       unit_positions={(1, 0): ""})
    table_reg.bind_row("Table 4.2", "testaccuracyheadline",
                       [None, _t2_live["test_accuracy"]],
                       unit_positions={(1, 0): ""})
    table_reg.bind_row("Table 4.2", "majorityclasstestbaseline",
                       [None, _t2_live["majority_baseline_test_accuracy"]],
                       unit_positions={(1, 0): ""})
    table_reg.bind_row("Table 4.2", "confusionmatrixrowstrueabcolspredab",
                       [None, _t2_live["confusion_matrix"]])
    table_reg.bind_row("Table 4.2", "signedcontributionwjmubjmuajpeakamplitude",
                       [None, _exp_contrib[0]])
    table_reg.bind_row("Table 4.2", "signedcontributionwjmubjmuajdominantfrequencyhz",
                       [None, _exp_contrib[1]])
    table_reg.bind_row("Table 4.2", "signedcontributionwjmubjmuajhighbandenergyratio",
                       [None, _exp_contrib[2]])
    table_reg.bind_row("Table 4.2", "sumofsignedcontributionsmathbfwtopmubmua",
                       [None, float(np.sum(_exp_contrib))])
    for _ev in _exp_chain_rows:
        table_reg.bind_row("Table 4.3", f"{_ev['truth_time_s']:.2f}", [
            _ev["truth_time_s"], _ev["time_s"], None, _ev["features"],
            _ev["score"], None,
        ])
    for _tier in ("T0", "T1", "T2"):
        _dd = _exp_det[_tier]
        _cc = _exp_cls[_tier]
        if _tier == "T0":
            _note = [expected_snapshot["shifted_train_count"],
                     expected_snapshot["train_t2_count"],
                     expected_snapshot["max_shift_train"],
                     _exp_det["T0"]["fp"]]
        elif _tier == "T1":
            _note = [_exp_cls["T1"]["test_count"]]
        else:
            _note = [_exp_cls["T2"]["train_count"]
                     + _exp_cls["T2"]["test_count"]]
        _unit_positions = {(4, 0): "", (5, 0): "", (6, 0): ""}
        if _tier == "T0":
            _unit_positions[(7, 2)] = "s"
        table_reg.bind_row("Table 5.1", _tier, [
            None,
            [_dd["n_detected"], _dd["tp"], _dd["fp"], _dd["fn"]],
            _cc["train_count"], _cc["test_count"], _cc["train_accuracy"],
            _cc["test_accuracy"], _cc["majority_baseline_test_accuracy"], _note,
        ], unit_positions=_unit_positions)
    _tc = table_reg.verify(cells)
    print("[table_check] verified_tables=" + ",".join(
        f"{k}:{_tc[k]}rows" for k in sorted(_tc)))
    out_path = NB_DIR / FILENAME
    execute_and_save(cells, out_path)
    print("[done] Volume 03 built")


if __name__ == "__main__":
    build()
